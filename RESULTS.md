# lkv results

Measured December 2026 on NVIDIA B300 (one GPU per server), CUDA 13, vLLM `0.36.0rc1.dev224+g971619a1c`,
LMCache `dev` at `7f8fc05` with the lkv patches, MP mode, chunk size 256, bf16 KV cache, speculative decoding on
(each model's assistant draft model). Models: `google/gemma-4-31B-it` and `meta-models/Muse-Glimmer-30B`.

Summary:

- **Quality.** At 2–4× neither model loses measurable quality on the full benchmark set (about ±1.7% resolution).
  Gemma 4 stays within noise up to 8×, Muse up to 8–10×. Past that point, multi-turn shared context and 64K
  retrieval degrade first.
- **Transfer cost (ratio 4).** Loads are 1.75–3× faster than loading uncompressed KV, because decoding on the GPU
  beats moving 4× more bytes over PCIe. Stores of large chunks are faster than uncompressed too. The encoder uses
  more GPU time than a plain copy, so stores interfere more with the model's own kernels.
- **End to end (Gemma 4, agentic traffic).** Under light load, where vLLM's own prefix cache serves almost every
  reuse, lkv matches lossless LMCache. Under heavy load, where the CPU cache is too small for the working set, lkv
  serves 25% more tokens per second at 24% lower median TTFT: the same memory keeps about 3.7× more tokens.

## 1. Quality

### Method

Each benchmark runs twice through a server with LMCache: once storing uncompressed KV (`lmc`, the reference) and
once with lkv at ratio N (`lkvN`). Single-turn prompts are sent twice: the first request stores the prefix and the
second loads it from the cache. Multi-turn and agent benchmarks reuse earlier turns naturally. vLLM's GPU prefix
cache is off, so every reused prefix comes from LMCache. Decoding is greedy everywhere.

| Ability | Benchmark | Full profile | Quick profile |
|---|---|---|---|
| Long-context retrieval | RULER, 13 tasks, generated with each model's tokenizer | 16K / 32K / 64K × 50 per task (1950) | 16K / 64K × 20 per task (520) |
| Long-document understanding | LongBench v2, multiple choice, middle-truncated to 120K | 503 | 150 |
| Multi-turn shared context | SCBench, 12 tasks, multi-turn mode | 30 per task (360 items, ~1750 turns) | 10 per task (120) |
| Agent tool calling | BFCL v4 multi-turn (base, miss_func, miss_param, long_context) | 800 | 200 |
| | τ²-bench airline / retail / telecom (user simulator and judge on the served model) | 278 | – |
| | SWE-bench Verified, 100-task repo-stratified subset, mini-swe-agent | 100 | – |

For each benchmark, retention is the paired mean score with lkv divided by the mean score without it. **Q** is the
average retention of the four abilities, 25% each; inside the agent ability, the benchmarks are weighted equally.
95% intervals combine item bootstrap and run-to-run noise. A full run takes about 8 hours per arm; a quick run
takes about 2 hours and resolves about ±3%.

Lossless (`lmc`) absolute scores:

| Model | RULER | LongBench v2 | SCBench | BFCL | τ² | SWE-bench |
|---|---|---|---|---|---|---|
| Gemma 4 31B | 0.979 | 0.569 | 0.602 | 0.672 | 0.583 | 0.685 |
| Muse Glimmer 30B | 0.908 | 0.551 | 0.688 | 0.427 | 0.572 | 0.710 |

### Gemma 4 31B

| Ratio | Profile | Q (95% CI) | Retrieval | Long-doc | Multi-turn | Agent |
|---|---|---|---|---|---|---|
| 2× | full | 100.3% [98.5, 102.2] | 99.5% | 100.0% | 100.3% | 101.3% |
| 3× | full | 98.4% [96.6, 100.1] | 99.6% | 99.0% | 98.3% | 96.6% |
| 4× | full | 99.1% [97.6, 100.7] | 98.2% | 100.7% | 98.2% | 99.4% |
| 5× | quick | 100.5% [98.0, 103.5] | 99.5% | 103.4% | 99.1% | 100.0% |
| 6× | quick | 99.6% [96.8, 102.4] | 98.3% | 98.9% | 97.3% | 104.1% |
| 8× | quick | 99.6% [97.0, 102.5] | 98.4% | 98.9% | 98.7% | 102.4% |
| 10× | quick | 95.8% [92.1, 99.7] | 93.5% | 100.0% | 94.4% | 95.1% |
| 12× | quick | 87.9% [84.1, 91.8] | 83.1% | 83.1% | 87.7% | 97.6% |
| 16× | quick | 82.3% [78.0, 86.6] | 79.1% | 78.7% | 81.1% | 90.2% |

The Gemma rows up to 8× were measured with an earlier build that had a quality bug at low ratios. The released
build is equal or better there.

### Muse Glimmer 30B

| Ratio | Profile | Q (95% CI) | Retrieval | Long-doc | Multi-turn | Agent |
|---|---|---|---|---|---|---|
| 2× | full | 100.2% [98.4, 102.2] | 100.2% | 100.7% | 99.3% | 100.5% |
| 3× | full | 100.9% [98.9, 102.8] | 100.1% | 103.2% | 99.4% | 100.8% |
| 4× | full | 100.5% [98.8, 102.3] | 99.4% | 104.7% | 99.6% | 98.3% |
| 8× | quick | 103.1% [99.1, 107.5] | 102.0% | 106.0% | 99.2% | 105.3% |
| 10× | quick | 96.7% [92.9, 101.4] | 98.5% | 101.2% | 92.5% | 94.7% |
| 12× | quick | 93.8% [89.8, 98.2] | 97.0% | 103.6% | 78.9% | 95.9% |
| 14× | quick | 89.2% [85.0, 94.0] | 94.4% | 103.6% | 67.8% | 91.1% |
| 16× | quick | 72.1% [67.4, 77.0] | 83.0% | 89.2% | 57.2% | 59.2% |

Values above 100% are noise: the intervals include 100%.

## 2. Transfer cost (microbenchmark, ratio 4)

The microbenchmark measures the codec on chunks captured from real requests, one object group at a time (Gemma 4:
g0 = sliding-window layers, g1 = global layers; Muse: g0, g1). It compares lkv with an uncompressed path that does
the same gather / scatter to and from vLLM's paged KV plus a PCIe copy of the raw bytes. PCIe measured
55–57 GB/s each way.

| Group | Raw chunk | Store ms/chunk, lkv / uncompressed | Store, raw-equivalent GB/s | Load ms/chunk, lkv / uncompressed | Load, raw-equivalent GB/s |
|---|---|---|---|---|---|
| Gemma 4 g0 | 25 MiB | 2.11 / 3.77 | 99 (1.7× PCIe) | 1.38 / 3.93 | 152 (2.7× PCIe) |
| Gemma 4 g1 | 2.5 MiB | 0.257 / 0.379 | 81 (1.4×) | 0.131 / 0.396 | 161 (2.9×) |
| Muse g0 | 1.84 MiB | 0.258 / 0.281 | 60 (1.1×) | 0.115 / 0.293 | 135 (2.4×) |
| Muse g1 | 0.41 MiB | 0.127 / 0.064 | 27 (0.5×) | 0.038 / 0.067 | 89 (1.7×) |

- **Loads** are faster than uncompressed loads for every group: 1.75–3×.
- **Stores** of large chunks are faster too. Muse g1's chunks are small, and the encoder's fixed cost per batch
  makes its stores 2× slower than an uncompressed store.

The interference test runs each transfer next to a prefill-shaped GEMM (4096×8192 · 8192×8192) or a decode-shaped
GEMM (64×8192 · 8192×28672) on the same GPU. It reports how many milliseconds of the GEMM stream's progress each
chunk costs:

| Group | Per stored chunk, prefill / decode: lkv (uncompressed) | Per loaded chunk, prefill / decode: lkv (uncompressed) |
|---|---|---|
| Gemma 4 g0 | 1.18 / 1.21 (0.12 / 0.17) | 0.41 / 0.46 (0.19 / 0.35) |
| Gemma 4 g1 | 0.082 / 0.070 (0.011 / 0.018) | 0.020 / 0.022 (0.018 / 0.037) |
| Muse g0 | 0.082 / 0.073 (0.008 / 0.013) | 0.034 / 0.034 (0.013 / 0.027) |
| Muse g1 | 0.023 / 0.011 (0.002 / 0.003) | 0.007 / 0.006 (0.004 / 0.006) |

Encoding takes SM time that a plain copy does not, so a store costs the model 5–10× more GPU time than an
uncompressed store. A load costs about as much as an uncompressed load.

## 3. End to end: Gemma 4 31B, agentic traffic

The client is the InferenceX AgentX test case: multi-turn coding-agent sessions replayed from the
`semianalysisai/cc-traces-weka-062126` traces, with a closed loop of N concurrent sessions. Each point warms up,
then measures for 300 s (light load) or 900 s (heavy load). The server runs one B300 with GPU memory utilization
0.85, vLLM's prefix cache on, and a 240 GB LMCache CPU cache (L1). lkv runs at ratio 4.

### Light load: concurrency 4–16

| Concurrency | Arm | TTFT p50 / p90 ms | ITL p50 ms | Total tok/s | Prompt tokens cached |
|---|---|---|---|---|---|
| 4 | lossless | 266 / 1014 | 6.1 | 33,870 | 95.8% |
| 4 | lkv 4× | 257 / 1230 | 6.0 | 33,144 | 95.7% |
| 8 | lossless | 231 / 1422 | 6.2 | 36,210 | 94.2% |
| 8 | lkv 4× | 231 / 1390 | 6.4 | 36,182 | 94.5% |
| 16 | lossless | 294 / 2831 | 7.0 | 45,975 | 93.0% |
| 16 | lkv 4× | 308 / 2344 | 7.3 | 46,636 | 93.0% |

The two arms are within noise. At this load, vLLM's GPU prefix cache serves almost every reused prefix, so few
loads come from LMCache.

### Heavy load: concurrency 32

| Arm | TTFT p50 / p90 ms | ITL p50 ms | E2E p50 ms | Total tok/s | Prompt tokens cached | Cached in GPU / in LMCache |
|---|---|---|---|---|---|---|
| lossless | 11,901 / 112,657 | 129 | 61,499 | 14,639 | 36% | 33% / 1% |
| lkv 4× | 9,033 / 97,538 | 86 | 49,669 | 18,236 (+24.6%) | 54% | 20% / 32% |

At this load the GPU cache no longer holds the sessions, and reuse depends on the CPU cache.

- LMCache stores Gemma 4's sliding-window layers for every chunk, so a token takes about 0.9 MB in the CPU cache.
  vLLM keeps only the window for those layers on the GPU.
- At the first eviction, the 240 GB cache held about 245K tokens without compression and about 915K with lkv
  (3.7×). The GPU cache holds about 560K.
- Lossless LMCache therefore serves almost nothing the GPU cache missed: 2% of the missed prompt tokens. lkv
  serves 40%.
- The result is 25% higher throughput and 24% lower median TTFT.
