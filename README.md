# llm-serving-engine

An LLM inference server written from scratch in PyTorch and Triton: paged KV cache, continuous batching, custom
kernels and an OpenAI-compatible streaming API. It is benchmarked like for like against vLLM on one 8 GB laptop GPU,
and paired with a measured study of what serving costs per language, with Armenian as the focus.

Qwen3-1.7B on an RTX 4070 Laptop GPU (8 GB):

- **Level with vLLM 0.34 in bf16**: 94-103% of its throughput from 1 to 64 concurrent clients. With 8-bit weights,
  87-99%.
- **Serving Armenian costs 8 times the GPU time of English** for the same content, and 4-bit quantization damages it
  almost 4 times as much.

![this engine against vLLM](results/plots/vs_vllm.png)

## What is in it

- **Model code from the weights up.** A Qwen3 decoder (grouped-query attention, QK-norm, RoPE, SwiGLU) loaded straight
  from safetensors; logits bit-identical to `transformers`.
- **Paged KV cache.** 16-token blocks with a block table per sequence; prefix caching through chained block hashes.
- **Scheduler.** Continuous batching with chunked prefill under a 2,048-token budget, preemption by recompute, an
  admission watermark that keeps running requests from being preempted, and a static-batching mode for comparison.
- **Triton kernels.** Paged decode attention that walks the block table with an online softmax, and an INT8
  weight-only matmul autotuned per batch size.
- **CUDA graphs** for decode steps, and element-wise operations fused with `torch.compile`.
- **Server.** OpenAI-compatible `/v1/completions` and `/v1/chat/completions` with streaming.
- **Benchmark harness.** A closed-loop load generator (time to first token, time per output token, throughput) and
  runners for this engine, vLLM and a `transformers` baseline.
- **Tests** against `transformers` and against the plain model, for every scheduling mode and both kernels.

## Against vLLM, like for like

Output tokens per second, mean of two runs with the servers alternating. Same request trace, limits and sampling for
both, prefix caching off on both, and at 32 and 64 clients (where the KV cache fills up) the same KV-cache size.

| Concurrent clients | 1 | 4 | 16 | 32 | 64 |
|---|---|---|---|---|---|
| this engine, bf16 | 64 | 213 | 564 | 811 | 827 |
| vLLM 0.34, bf16 | 66 | 220 | 599 | 798 | 801 |
| this engine, INT8 weights | 98 | 309 | 713 | 944 | 1,019 |
| vLLM 0.34, FP8 weights | 100 | 323 | 818 | 1,063 | 1,158 |

vLLM stays ahead with 8-bit weights under load: its FP8 path multiplies in 8 bits, while the INT8 kernel here stores
weights in 8 bits but multiplies in bf16. vLLM ran with its default settings apart from the shared limits.

**Getting there.** A decode step for 16 sequences went from 96 ms to 13 ms, one measured change at a time:
hand-written grouped attention instead of PyTorch's slow fallback kernel (39 ms), a head-major cache layout (32), the
Triton attention kernel (23), INT8 weights (17), CUDA graphs (16) and fused element-wise operations (13). The matmuls
now run within 5-6% of the time it takes just to read the weights from GPU memory.

**Measuring fairly.** The first comparison had two flaws, both caught by numbers that looked too good. vLLM enables
prefix caching by default, so it was skipping prompts it had already seen at the previous load level: its first-token
waits looked three times shorter than they are. And the engine had given itself a larger KV cache than vLLM. Both are
fixed above; `REPORT.md` has the details.

## What serving costs per language

The same FLORES-200 sentences in 20 languages, so the content is fixed and only the language changes.

| | English | Russian | Armenian | Tamil |
|---|---|---|---|---|
| Qwen3 tokens per sentence | 27 | 48 | 144 | 167 |
| GPU time to serve the same passage | 1x | 2.1x | 8.0x | 10.1x |
| Requests that fit in the KV cache at once | 171 | 95 | 32 | 28 |
| Quality lost at 4-bit weights (bits per character) | +3.8% | +6.1% | +14.6% | +16.7% |

![serving cost by language](results/plots/lang_serving.png)

- **Cost grows faster than the token count**, as the token premium to the power 1.21: longer requests take more steps
  and also crowd the KV cache, so fewer run at once.
- **Quantization damage tracks the token premium** across all 20 languages (Pearson r = 0.88). The languages that cost
  most to serve also lose most to compression. INT8 costs under 0.5% everywhere.
- **Newer tokenizers close much of the gap** for Armenian: 3.6x in Qwen3.5, 1.8x in gpt-oss, against 5.3x in Qwen3.

## Run it

Needs an NVIDIA GPU with 8 GB or more and Python 3.12. Tested with the versions in `requirements.txt`.

```bash
pip install -r requirements.txt
./data/download_flores.sh                  # FLORES-200, for the benchmarks and the language study

python -m tests.test_model_matches_hf      # downloads Qwen3-1.7B on first use; logits against transformers
python -m tests.test_engine graphs         # every scheduling mode against the plain model
python -m tests.test_triton_attn           # attention kernel against a PyTorch reference
python -m tests.test_triton_w8             # INT8 matmul against dequantize-then-matmul
```

Serve:

```bash
python -m engine.server --port 8000 --attn triton --cuda-graphs --compile [--quant int8] [--prefix-caching]

curl localhost:8000/v1/chat/completions -H 'content-type: application/json' \
  -d '{"messages": [{"role": "user", "content": "What is the capital of Armenia?"}], "max_tokens": 40}'
```

Reproduce the results (vLLM goes in its own environment, `.venv-vllm`, see `requirements.txt`):

```bash
python -m bench.make_trace mixed           # request traces from FLORES-200 text (also: sysprompt)
python -m bench.run_headtohead 2 graphs_compile,vllm,graphs_int8_compile,vllm_fp8
python -m bench.run_headtohead 2 graphs_compile_kvmatch,graphs_int8_compile_kvmatch 32,64   # vLLM's KV size
python -m bench.run_prefix                 # prefix caching on a shared-system-prompt trace
python -m bench.run_lang                   # serving cost per language
python -m study.tokenizer_cost             # token premium per language and tokenizer
python -m study.quant_by_language          # quantization damage per language
python -m bench.make_report                # plots and tables into results/
```

## Layout

| Path | What it is |
|---|---|
| `engine/model.py` | Qwen3 decoder from the safetensors files; paged and dense forward passes |
| `engine/kv_cache.py` | Paged KV cache and block manager with prefix caching |
| `engine/engine.py` | Sequences, scheduler, batch building, CUDA graphs, sampling |
| `engine/triton_attn.py` | Paged decode attention kernel |
| `engine/triton_w8.py` | INT8 weight matmul kernel |
| `engine/quant.py` | Weight quantization: INT8, FP8, simulated INT4 and INT3 |
| `engine/server.py` | OpenAI-compatible HTTP server with streaming |
| `baseline/hf_server.py` | Baseline: `transformers` `generate()`, one request at a time |
| `bench/` | Trace builder, load generator, benchmark runners, profilers, report generator |
| `study/` | Language study: tokenizer cost, serving cost, quantization damage |
| `tests/` | Correctness tests |
| `results/` | Raw benchmark results, plots, tables |

[`REPORT.md`](REPORT.md) has the full results, what was tried and dropped, and the limits of this work.
[`notes.md`](notes.md) is the engineering log, in the order things happened.

## Limits

One GPU and one model size; closed-loop clients on a synthetic length distribution; the language results come from one
model. The comparison holds for this setup and vLLM's default settings, not in general.

Code: MIT (see `LICENSE`). Data: FLORES-200 (CC BY-SA 4.0). Model: Qwen/Qwen3-1.7B (Apache 2.0).
