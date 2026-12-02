# Working notes

Chronological log of what was built, measured and decided. Newest at the bottom.

## 2026-12-02, night 1

**Setup.** RTX 4070 Laptop (8 GB), CUDA 12.9 toolkit, driver 580. Main environment: PyTorch 2.11 (cu130),
transformers 4.57.3, Triton 3.6. vLLM 0.34.0 lives in its own virtual environment (`.venv-vllm`, PyTorch 2.14) so it
cannot change the main one. Model: Qwen3-1.7B (Apache 2.0). FLORES-200 downloaded to `data/raw/` (not committed).

**Model from scratch** (`engine/model.py`). Loads the safetensors directly. Checked against transformers on 8 prompts
in English, Armenian, Russian and code: logits bit-identical, greedy continuations identical when both recompute
without a cache (`tests/test_model_matches_hf.py`).

**Engine** (`engine/engine.py`, `engine/kv_cache.py`). Paged KV cache with 16-token blocks, continuous batching with
chunked prefill under a 2,048-token budget per step, preemption by recompute when blocks run out, prefix caching with
chained block hashes. `tests/test_engine.py` checks every mode against the dense model: batched, chunked prefill (8
tokens per step), static batching and a cache too small for the batch (4 preemptions) all give identical greedy
outputs over 48 tokens. Prefix caching: 84 of 89 block lookups hit; first-token logits differ from a fresh
computation by at most 0.3 with the same top-1 and top-5, which is bf16 rounding from reusing keys computed in a
differently shaped batch, not an error (a wrong block or position changes the logits completely).

**First speed problem.** First load test: 145 ms per engine step with 16 sequences, GPU 35 % busy. Profiling showed
attention at 85 % of the step: with a padding mask plus grouped-query heads, PyTorch's `scaled_dot_product_attention`
uses its reference "math" kernel, which copies keys and values to expand the heads and converts them to float32.
Fix: decode attention written as two bf16 matmuls over grouped heads (`_decode_attn`), and prefill attention with
heads expanded explicitly so the fused kernels apply. 96 ms -> 39 ms.

**Cache layout.** The gathered keys then needed a reordering copy per layer. Switching the cache to head-major
`[kv_heads, slots, head_dim]` makes the gather produce the matmul's layout directly. 39 ms -> 32 ms at 16 sequences;
47 ms at 64 sequences with 800-token contexts. Fusing Q/K/V and gate/up projections changed almost nothing (32.0 ->
31.8 ms): the GPU was already busy, not waiting on kernel launches.

**Where a decode step goes now** (16 sequences, ~500-token context): linear layers 14.6 ms (the weights alone take
about 13 ms to read at this GPU's memory bandwidth, so this is near the floor), gathering keys and values out of the
paged cache 7 ms, attention matmuls 5 ms.

**Triton paged attention** (`engine/triton_attn.py`). One program per (sequence, KV head), walks the block table in
64-token tiles with an online softmax, so the gathered copy is never written. Matches a PyTorch reference within
0.008 (bf16 rounding) for 1-64 sequences and contexts up to 2,048 (`tests/test_triton_attn.py`). Optional:
`--attn triton`.

**Tokenizer cost** (`study/tokenizer_cost.py`). Same 1,012 FLORES sentences: Qwen3's tokenizer needs 5.27x as many
tokens for Armenian as for English (Tamil 6.1x, Georgian 5.2x, Greek 4.9x, Hindi 4.4x). Qwen3.5's larger vocabulary
cuts Armenian to 3.6x; gpt-oss's o200k to 1.8x.

**First benchmark sweep** (02:13-02:46; trace of 256 requests, prompts mean 531 tokens, outputs mean 212, greedy with
ignore_eos, closed loop). Output tokens/s at 1 / 16 / 64 clients:

| Server | 1 | 16 | 64 | TPOT p50 at 32 clients |
|---|---|---|---|---|
| this engine, continuous | 51 | 291 | 354 | 84.5 ms |
| this engine, static batching | 50 | 219 | 327 | 63.4 ms |
| this engine, continuous + INT8 (torch `_weight_int8pack_mm`) | 17 | 156 | 278 | 125.8 ms |
| transformers generate, no batching | 50 | - | - | - |
| vLLM 0.34 | 66 | 599 | 803 | 31.9 ms |

Continuous beats static on throughput and, above all, on time to first token (4 clients: 111 ms against 4.9 s; the
transformers baseline queues to 13.5 s). vLLM is 2.3x faster under load; the gap is in time per output token.
PyTorch's int8 weight matmul is about 3x slower than bf16 on this GPU, so INT8 as first implemented is a pure loss.

**Triton INT8 matmul** (`engine/triton_w8.py`): reads int8 weights and converts them to bf16 inside the kernel, scale
applied to the accumulator. Written while the quantization study held the GPU; testing next.

**CUDA graphs** for decode-only steps (`DecodeGraphs` in `engine/engine.py`): one recording per batch size up to
128, inputs in fixed buffers, padded rows write to a reserved block. Requires the Triton attention.

**Quantization by language** (`study/quant_by_language.py`, first 300 FLORES devtest sentences per language). INT8
per channel: under 0.5% change in bits per character everywhere. INT4 (groups of 128): English +3.8%, Armenian
+14.6%, Greek +17.8%, Tamil +16.7%. Across 20 languages the 4-bit damage correlates with Qwen3's token premium
(Pearson 0.88, Spearman 0.82).

**Triton INT8 matmul** works: within 0.8% of dequantize-then-matmul. Isolated per-layer timings were flattered by
the 32 MB L2 cache (int8 weights of one layer fit, bf16 ones do not), so judged on whole decode steps instead.

**Decode step after each change** (16 sequences, ~500 context): Triton attention 31.8 -> 23.0 ms (64 sequences: 49.2
-> 26.9); + INT8 weights 17.2 ms; + CUDA graphs 16.2 ms. One sequence: 11.3 ms with graphs and INT8.

**Bug found by the tests:** with CUDA graphs, a sequence whose prompt is still being prefilled can get a one-token
chunk; the graph path sampled a token for it. Fixed: only sequences whose last known token is being computed sample.

**Measurement artifact:** the first INT8 sweep paid for Triton autotuning during the first benchmark requests. The
server now warms up every batch-size bucket at start; INT8 rerun (c=1: 49 -> 61 tokens/s).

**Second sweep** (output tok/s at 1 / 16 / 32 / 64 clients): Triton 53 / 478 / 672 / 704; Triton + graphs 58 / 510 /
706 / 717; Triton + graphs + INT8 85 / 632 / 810 / 865. vLLM FP8 weights: 100 / 878 / 1,113 / 1,224. Like for like:
89% of vLLM in bf16 at 64 clients, 71% with 8-bit weights.

**Prefix caching** (shared ~800-token system prompt, 16 clients): bf16 331 -> 619 tokens/s with caching (vLLM bf16
674); INT8 328 -> 743 (vLLM FP8 915).

**Serving cost by language** (`study/lang_serving.py`, 64 passages, 32 clients, INT8 engine): English 11.9
passages/s, Armenian 1.48 (8.0x slower), Tamil 1.17. Time per passage ~ token premium^1.21 (r = 0.996). KV cache
fits 171 English requests, 32 Armenian.

**Tried, not adopted:** variable-length FlashAttention prefill (correct, no faster: prefill matmuls already run at
cuBLAS speed, ~36 TFLOPS); `torch.compile` of element-wise ops (10% faster decode, but logits drifted up to 5% from
the reference).

**Per-step timing at 64 clients** (inside the engine thread): 41 ms per step, 0.03 ms pushing tokens to the HTTP
streams, no idle gap between steps; the server and Python's global lock are not the bottleneck. 37% of step time goes
to steps that contain a prompt chunk. 57 preemptions in one run: requests admitted whenever any block was free, then
running requests ran out of room. **Admission watermark** (admit only while one free block per running sequence
remains): preemptions 57 -> 3, tokens computed per step 137 -> 113, throughput within noise. Kept (`--watermark 1`).

**FP8 weights and activations** (`--quant fp8`, per-tensor scales, `torch._scaled_mm`): bits per character within
1.3% of bf16 (Armenian +1.3%, others under 0.6%), but prompt processing only 6% faster than bf16 and decoding a bit
slower than INT8: quantizing activations costs extra memory passes. Per-row scaling: accurate, slower than bf16 here.
Not adopted.

**Benchmark flaw found, vLLM numbers redone.** The repeated head-to-head showed vLLM returning first tokens for
two prompts totalling 1,250 tokens in 40 ms, which would need over 100 TFLOPS; this GPU's matmuls reach about 36. Cause: vLLM turns prefix caching on by
default, and the load levels reuse the first requests of the trace (12, then 32, 96, 128, 192), so vLLM skipped
prefill for prompts seen at the previous level. The engine ran with prefix caching off. Every vLLM run on the mixed
trace (the sweep, and the first head-to-head attempt) is set aside in `results/raw/vllm_prefix_cache_on/`; vLLM now
runs with `--disable-prefix-caching` on that trace (left on for the shared-system-prompt trace, where caching is the
point and both servers use it). Head-to-head rerun with two repeats per configuration, servers alternating.

**Head-to-head, clean** (prefix caching off on both, two runs each, servers alternating, runs within 3%), output
tok/s at 1 / 4 / 16 / 32 / 64 clients: engine bf16 59 / 194 / 513 / 712 / 782, vLLM bf16 66 / 219 / 596 / 792 / 797;
engine INT8 86 / 270 / 633 / 815 / 934, vLLM FP8 99 / 322 / 814 / 1,062 / 1,157. With the cache on, vLLM had been
3-4% faster in throughput and its worst first-token wait at 16 clients three times shorter (0.34 s against 1.02 s).

**KV-cache size was not matched either.** vLLM at 85% memory: 22,016 tokens (bf16), 34,304 (FP8). Engine default:
27,136 and 39,056. Engine rerun with vLLM's sizes (`graphs_kvmatch`, `graphs_int8_kvmatch`) at 32 / 64 clients: bf16
738 / 753 (93% / 94% of vLLM), INT8 836 / 929 (79% / 80%). So 86-94% of vLLM in bf16, 78-87% with 8-bit weights.

**Where the single-client gap is** (torch profiler, one sequence, 500-token context): bf16 step 16.7 ms = matmuls
14.0 (weight-read floor 13.4 ms at 256 GB/s) + attention 0.5 + ~12 small element-wise kernels 2.2. INT8: 11.2 ms =
matmuls 8.4 (floor 7.9) + the same small kernels. vLLM: 14.9 and 9.9 ms. The matmuls are near the floor; the gap is
the unfused small kernels.

**`torch.compile` drift resolved: rounding order, not an error.** Eager bf16 and compiled bf16 (same weights) against
an fp32 run of the model on the CPU, 60 FLORES passages in English, Armenian, Russian, Chinese and Tamil (10,717
positions): mean KL to fp32 0.00149 (eager) and 0.00134 (compiled); top-1 agreement 98.41% and 98.34%; loss +0.13%
and +0.10% over fp32. Compiled and eager differ from each other by the same amount (KL 0.00135). The fused kernels
keep intermediates in fp32 rather than rounding to bf16 between operations, which is why the logits differ from
transformers. Decode step, eager -> compiled (CUDA graphs, ~500 context): bf16 16.4 -> 15.2 ms (1 seq), 20.8 -> 19.0
(16), 28.8 -> 26.4 (64); INT8 10.9 -> 9.6, 15.1 -> 13.4, 23.3 -> 21.8. Engine tests pass with it on. Adopted as the
server's `--compile`. (A first version of this check kept full-vocabulary log-probabilities for every passage in RAM,
~15 GB per run, and was killed for lack of memory; the rerun keeps only per-passage sums.)

**Final head-to-head, compiled engine** (`--compile`; two runs each, servers alternating), output tok/s at 1 / 4 / 16
/ 32 / 64 clients: engine bf16 64 / 213 / 564 / 780 / 860, vLLM bf16 66 / 220 / 599 / 798 / 801; engine INT8 98 / 309
/ 713 / 905 / 1,014, vLLM FP8 100 / 323 / 818 / 1,063 / 1,158. With vLLM's KV-cache size at 32 / 64 clients: bf16
811 / 827 (102% / 103%), INT8 944 / 1,019 (89% / 88%). Like for like: 94-103% of vLLM in bf16, 87-99% in 8-bit. At
one client: 15.4 against 14.9 ms per token (bf16), 9.9 against 9.8 (8-bit). The morning's uncompiled runs are in
`results/raw/h2h_before_compile/`.
