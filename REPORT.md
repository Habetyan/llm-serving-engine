# Report: a from-scratch serving engine, and what serving costs per language

Hardware: one RTX 4070 Laptop GPU (8 GB). Model: Qwen3-1.7B. Built and measured in December 2026; raw numbers are in
`results/`, the log of what was done and why in `notes.md`.

## Summary

- **The engine is correct.** The model code gives logits bit-identical to `transformers`, and every scheduling mode
  (continuous and static batching, chunked prefill, preemption, prefix caching, CUDA graphs) reproduces the plain
  model's greedy output in the tests.
- **It matches vLLM 0.34 in bf16 and comes close with 8-bit weights.** Across 1 to 64 concurrent clients it reaches
  94-103% of vLLM's throughput with bf16 weights and 87-99% with 8-bit weights (INT8 here, FP8 in vLLM). Both
  servers ran with prefix caching off and the same KV-cache size; each configuration ran twice with the servers
  alternating. At one client the engine produces a token every 15.4 ms in bf16 (vLLM 14.9) and every 9.9 ms with
  8-bit weights (vLLM 9.8).
- **Two flaws in the first comparison were caught and fixed.** vLLM's default prefix caching let it skip prompts it
  had already seen, which made its worst first-token wait look three times shorter than it is, and the engine had
  given itself a larger KV cache than vLLM.
- **The speed came from measured steps.** A decode step for 16 sequences went from 96 ms to 13 ms: hand-written
  grouped-query attention instead of PyTorch's fallback kernel, a Triton kernel that reads the paged cache directly, a
  Triton INT8 matmul, CUDA graphs and fused element-wise operations.
- **Serving Armenian on Qwen3 costs about 8 times as much as English for the same content.** The tokenizer needs 5.3
  times as many tokens for an Armenian sentence, and longer requests also crowd the KV cache, so fewer fit at once.
- **Quantization hurts Armenian almost four times as much as English.** At 4 bits, bits per character rise by 14.6%
  for Armenian and 3.8% for English. Across 20 languages, the damage tracks the tokenizer's token premium
  (Pearson r = 0.88): the languages that cost most to serve also lose most to compression.

## 1. The engine

| Part | What it does |
|---|---|
| Model (`engine/model.py`) | Qwen3 decoder loaded from safetensors: RMSNorm, RoPE, grouped-query attention with QK-norm, SwiGLU MLP; fused QKV and gate/up projections |
| Paged KV cache (`engine/kv_cache.py`) | 16-token blocks, head-major layout, a block table per sequence; about 27,000 cached tokens with bf16 weights, 39,000 with INT8 weights |
| Scheduler (`engine/engine.py`) | Continuous batching: requests join and leave every step; prefill and decode share a 2,048-token budget, long prompts are chunked; preemption by recompute when blocks run out; admission keeps one free block per running sequence; a static-batching mode for comparison |
| Prefix caching | Full blocks registered under a chained hash of their tokens; a request with a known prefix reuses those blocks |
| Triton decode attention (`engine/triton_attn.py`) | One program per sequence and KV head, walking the block table with an online softmax |
| Triton INT8 matmul (`engine/triton_w8.py`) | INT8 weights converted to bf16 inside the kernel, per-channel scale on the accumulator, autotuned per batch size |
| CUDA graphs | Decode-only steps recorded once per batch size (1-128) and replayed |
| Fused element-wise ops | Normalization, rotary embedding and activation compiled into single kernels with `torch.compile` (`--compile`) |
| Server (`engine/server.py`) | OpenAI-compatible `/v1/completions` and `/v1/chat/completions` with streaming |

Correctness (`tests/`): logits identical to `transformers` on prompts in four languages and code; the engine's greedy
output matches the dense model over 48 tokens for batched, chunked, static, preempted and graph-replayed runs.
Prefix caching changes first-token logits by at most 0.3 (same top-5): bf16 rounding from reusing keys computed in a
differently shaped batch.

With `--compile`, logits no longer match `transformers` bit for bit: the fused kernels keep intermediate values in
float32 instead of rounding to bf16 between operations. To check this is rounding and not an error, both versions
were compared with a float32 run of the same model (10,717 token positions, FLORES passages in English, Armenian,
Russian, Chinese and Tamil):

| bf16 version | Mean KL to float32 | Top-1 agreement with float32 | Loss vs float32 |
|---|---|---|---|
| Plain (matches `transformers`) | 0.00149 | 98.41% | +0.13% |
| Compiled | 0.00134 | 98.34% | +0.10% |

The compiled version is as close to float32 as the plain one; the two differ from each other by the same small
amount (KL 0.00135).

## 2. Speed: how it got there

Time for one decode step, 16 sequences with ~500 tokens of context each:

| Version | Step time | What changed |
|---|---|---|
| First version | 96 ms | PyTorch `scaled_dot_product_attention` with a padding mask and grouped heads falls back to its slow reference kernel (copies keys to expand heads, converts to float32); attention was 85% of the step |
| Hand-written grouped attention | 39 ms | Two bf16 matmuls over grouped heads, no expansion copy |
| Head-major cache layout | 32 ms | Gathered keys come out in the matmul's layout, no reordering copy |
| Triton paged attention | 23 ms | No gathered copy at all |
| Triton INT8 weights | 17 ms | Half the bytes read per weight; decoding is limited by memory bandwidth |
| CUDA graphs | 16 ms | Kernel launch overhead removed |
| Fused element-wise ops | 13 ms | About a dozen small kernels per layer become a few; 11% faster than without, measured in the same session (15.1 to 13.4 ms) |

Where the time goes now, from a GPU profile at one sequence: the matmuls take within 5-6% of the time needed just
to read the weights at this GPU's 256 GB/s (14.0 ms against 13.4 ms in bf16; 8.4 against 7.9 ms with INT8). Before
the element-wise fusion, the rest of the step (attention and the small kernels) took 2.7 ms.

![optimization steps](results/plots/optimization_steps.png)

## 3. Benchmark against vLLM

Trace: 256 requests from FLORES-200 English text, prompts 64-1,024 tokens (mean 531), outputs 32-384 tokens (mean 212),
greedy decoding with `ignore_eos` so every server does identical work. Closed loop: each client sends its next request
when the previous one finishes. Same limits for every server: 128 sequences, 2,048 batched tokens per step, 4,096-token
context. Prefix caching off everywhere (see "Measuring fairly").

Output tokens per second:

| Server | 1 client | 4 | 16 | 32 | 64 |
|---|---|---|---|---|---|
| transformers `generate`, one request at a time | 50 | 50 | | | |
| this engine, static batching (first version) | 50 | 89 | 219 | 293 | 327 |
| this engine, continuous batching (first version) | 51 | 144 | 291 | 349 | 354 |
| this engine, final, bf16 | 64 | 213 | 564 | 780 | 860 |
| vLLM 0.34, bf16 | 66 | 220 | 599 | 798 | 801 |
| this engine, final, INT8 weights | 98 | 309 | 713 | 905 | 1,014 |
| vLLM 0.34, FP8 weights | 100 | 323 | 818 | 1,063 | 1,158 |

The final rows are the mean of two runs with the servers alternating; the two runs differ by at most 1.5%. The
first-version rows are single runs.

At 32 and 64 clients the KV cache is the limit, and the engine's default gives it more room than vLLM gives itself at
85% memory use (27,136 against 22,016 cached tokens in bf16; 39,056 against 34,304 with 8-bit weights). Rerun with
exactly vLLM's sizes (two runs each, which differed by up to 6%):

| Clients | Engine bf16 | vLLM bf16 | Ratio | Engine INT8 | vLLM FP8 | Ratio |
|---|---|---|---|---|---|---|
| 32 | 811 | 798 | 102% | 944 | 1,063 | 89% |
| 64 | 827 | 801 | 103% | 1,019 | 1,158 | 88% |

So, like for like: **94-103% of vLLM in bf16, 87-99% with 8-bit weights.** The smaller cache gave slightly higher
throughput at 32 clients (fewer requests run at once, so each step is shorter); the larger one mainly buys shorter
waits for the first token at 64 clients (median 1.9 s against 3.2 s with INT8).

![against vLLM](results/plots/vs_vllm.png)

### Measuring fairly

The first comparison had two flaws, both found by checking numbers that looked too good.

- **vLLM's prefix cache was on.** vLLM turns prefix caching on by default, and the load levels reuse the first
  requests of the trace (12, 32, 96, 128, then 192 requests), so vLLM skipped prompt processing for prompts it had
  seen at the previous level. The sign: two prompts totalling 1,250 tokens got their first tokens in 40 ms, which
  would need over 100 TFLOPS; this GPU's matmuls reach about 36. With the cache on, vLLM's throughput was only 3-4%
  higher, but its worst first-token wait at 16 clients looked three times shorter (0.34 s against 1.02 s). vLLM now
  runs with `--disable-prefix-caching` on this trace; the affected runs are kept in `results/raw/vllm_prefix_cache_on/`.
- **The engine had a bigger KV cache.** Fixed by the matched rerun above.

### What the numbers say

- **Continuous against static batching:** similar peak throughput, very different waiting. At 4 clients the worst time
  to first token is 0.3 s with continuous batching, 9.1 s with static batching and 18.8 s with no batching.
- **bf16: level with vLLM.** Within 3-6% at 1-16 clients and slightly ahead at 32-64 with the same cache size. This
  is against vLLM with its default settings on this GPU; a tuned vLLM may do better.
- **8-bit: vLLM ahead under load.** Level at one client (9.9 against 9.8 ms per token), 87-89% from 16 clients up.
  vLLM's FP8 path multiplies in 8 bits with the activation conversion fused into neighbouring kernels; the INT8
  kernel here stores weights in 8 bits but multiplies in bf16. That matters once batches are large enough for the
  matmuls to become compute-bound. An unfused FP8 attempt here gained almost nothing (section 5).
- **Bursts of prompts.** At 16 clients all 16 prompts (about 8,500 tokens) arrive at once. The 99th-percentile wait
  for the first token is 1.10 s here and 1.03 s in vLLM with bf16; with 8-bit weights 1.22 s here against 0.65 s for
  vLLM, whose FP8 matmuls are faster.
- **INT8 weights buy capacity, not just speed.** Smaller weights leave room for 44% more cached tokens (39,056 against
  27,136), so more requests run at once: at 64 clients the median wait for the first token drops from 5.7 s to 1.9 s.
- **Preemptions were wasted work, fixed with a watermark.** At 64 clients the KV cache is the limit (about 32 requests
  run at once). Admitting a new request whenever any block was free left running requests no room to grow, and the
  scheduler preempted them: 57 preemptions in one run, each recomputing its prompt and output. Admitting only while one
  free block per running sequence remains cut that to 3 and removed the recomputation (tokens computed per step 137 to
  113).
- **The HTTP server is not the bottleneck.** Per-step timing inside the engine thread at 64 clients: 41 ms per step in
  the model, 0.03 ms handing tokens to the streams, no idle time between steps.

### Prefix caching

Chat-style trace: 128 requests sharing an ~800-token system prompt, each with its own ~100-token question, 16 clients.
Measured before the element-wise fusion was added to the engine.

| Server | Output tok/s | Time to first token, median / p99 |
|---|---|---|
| this engine, bf16, no prefix caching | 331 | 154 ms / 1.7 s |
| this engine, bf16, prefix caching | 619 | 59 ms / 0.42 s |
| vLLM 0.34, bf16 (prefix caching on) | 674 | 80 ms / 0.39 s |
| this engine, INT8, no prefix caching | 328 | 168 ms / 2.1 s |
| this engine, INT8, prefix caching | 743 | 58 ms / 0.49 s |
| vLLM 0.34, FP8 (prefix caching on) | 915 | 64 ms / 0.29 s |

Prefix caching roughly doubles throughput when prompts share a long prefix (331 to 619 tokens/s in bf16).

## 4. What serving costs per language

All three measurements use FLORES-200, the same sentences translated into each language, so content is held constant.

### Tokens

![tokenizer premium](results/plots/tokenizer_premium.png)

Qwen3's tokenizer needs 5.3 times as many tokens for Armenian as for English (144 against 27 per sentence on
average); only Tamil is worse among the 20 languages. Newer tokenizers close much of the gap: Qwen3.5 (248k
vocabulary) 3.6x, DeepSeek-V3.2 3.0x, gpt-oss (o200k) 1.8x. Full table: `results/tokenizer_cost.md`.

### Serving cost, measured

The engine (INT8 weights, before the element-wise fusion; only the ratios matter here) served the same 64 passages
in each language at 32 concurrent clients. Each request asks the model to repeat one passage, so the work is set by
the language alone.

| Language | Output tokens per passage | Passages/s | vs English | Median latency (s) | vs English | Requests that fit in KV |
|---|---|---|---|---|---|---|
| English | 111 | 11.87 | 1.00x | 2.2 | 1.0x | 171 |
| Chinese | 124 | 9.45 | 0.80x | 2.6 | 1.2x | 153 |
| Japanese | 164 | 7.41 | 0.62x | 3.5 | 1.6x | 116 |
| Hebrew | 166 | 7.22 | 0.61x | 3.6 | 1.6x | 115 |
| Spanish | 169 | 7.14 | 0.60x | 3.7 | 1.7x | 113 |
| German | 173 | 7.07 | 0.60x | 4.0 | 1.8x | 111 |
| French | 175 | 6.76 | 0.57x | 3.9 | 1.8x | 109 |
| Arabic | 181 | 6.55 | 0.55x | 4.1 | 1.9x | 105 |
| Turkish | 177 | 6.50 | 0.55x | 4.0 | 1.8x | 108 |
| Korean | 187 | 6.07 | 0.51x | 4.2 | 1.9x | 102 |
| Russian | 200 | 5.55 | 0.47x | 4.5 | 2.1x | 95 |
| Swahili | 213 | 5.37 | 0.45x | 5.0 | 2.3x | 90 |
| Persian | 281 | 3.89 | 0.33x | 7.0 | 3.2x | 68 |
| Ukrainian | 281 | 3.84 | 0.32x | 7.1 | 3.2x | 68 |
| Amharic | 444 | 2.14 | 0.18x | 12.5 | 5.8x | 43 |
| Hindi | 482 | 1.92 | 0.16x | 14.1 | 6.5x | 40 |
| Greek | 543 | 1.62 | 0.14x | 16.4 | 7.5x | 35 |
| Georgian | 574 | 1.51 | 0.13x | 18.1 | 8.3x | 33 |
| Armenian | 589 | 1.48 | 0.12x | 18.3 | 8.4x | 32 |
| Tamil | 675 | 1.17 | 0.10x | 23.5 | 10.8x | 28 |

![serving cost by language](results/plots/lang_serving.png)

Time per passage grows faster than the token count: as the token premium to the power 1.21 (log-log fit over 19
languages, r = 0.996). Two effects add up. Each answer has more tokens to generate, and each request (prompt plus
answer) is longer, so fewer fit in the KV cache at once: 171 English requests, 32 Armenian ones. Serving an Armenian
user costs about 8 times as much GPU time as an English one for the same content, on this model.

### Quality under quantization

![quantization by language](results/plots/quant_by_language.png)

INT8 changes bits per character by less than 0.5% in every language. At 4 bits the damage ranges from +3.8% (English,
95% CI 3.2-4.3) to +17.8% (Greek); Armenian loses +14.6% (95% CI 13.8-15.6). The intervals (paired bootstrap over
sentences) do not overlap, so the gap between Armenian and English is not sampling noise. Across the 20 languages the
damage follows the token premium closely (Pearson r = 0.88, Spearman 0.82 at 4 bits). A plausible reading: both are
symptoms of how little of a language the model saw in training, so the languages that already cost most to serve also
have the least margin for compression.

Caveats: one model, round-to-nearest quantization (GPTQ or AWQ would lose less), 300 sentences per language, and a
correlation over 20 languages is suggestive, not proof of cause. Full table with intervals: `results/quant_by_language.md`.

## 5. Tried and not adopted

- **PyTorch's int8 weight matmul** (`torch._weight_int8pack_mm`): about 3x slower than bf16 here, so the first INT8
  configuration lost to plain bf16 (278 against 354 tokens/s at 64 clients). Replaced by the Triton kernel.
- **Variable-length FlashAttention for prefill** (`torch.nn.attention.varlen`): correct (passes every engine test) but
  no faster. Prefill is limited by the matrix multiplies, which already run at the speed of a bare cuBLAS matmul on
  this GPU (about 36 TFLOPS). Kept as an option (`--prefill-attn varlen`).
- **FP8 weights and activations** (`--quant fp8`, one scale per tensor, matmul in FP8 via `torch._scaled_mm`): quality
  fine (bits per character within 1.3% of bf16 in five languages; Armenian again the most affected), but only 6%
  faster prompt processing than bf16 and slightly slower decoding than INT8. Converting activations to FP8 takes
  extra passes over memory that eat most of the faster matmul; a fused kernel would be needed. Per-row FP8 scaling was
  accurate but slower than bf16 on this GPU.

## 6. Limits of this work

- One GPU, one model size. The comparison with vLLM holds for this setup only, and vLLM ran with its defaults apart
  from the shared limits, prefix caching off and 85% memory use; other settings might serve it better.
- The trace is synthetic in its lengths (uniform) even though the text is real.
- Closed-loop clients; an open-loop arrival process (Poisson) would show queueing differently.
- The INT8 kernel and the attention kernel were tuned only for this GPU.
- Laptop GPU timings move with temperature and clocks: the first sweep measured 717 tokens/s for a configuration that
  later gave 779-786. The final comparison therefore ran each configuration twice with the servers alternating. The
  optimization-steps chart (apart from its last bar) and the first-version rows come from single runs.
- The language results use one model (Qwen3-1.7B).

## 7. Next steps

1. FP8 with the activation conversion fused into the preceding normalization or activation kernel, so the matmuls
   run in 8 bits without extra passes over memory. That is where most of the remaining 8-bit gap is.
2. Repeat the quantization-by-language study on a second model family, and with GPTQ, to see whether the language gap
   holds.
3. Open-loop load (Poisson arrivals) and latency targets, as production serving is usually judged.
4. Serving the hybrid Qwen3.5 models, whose tokenizer needs a third fewer tokens for Armenian.
