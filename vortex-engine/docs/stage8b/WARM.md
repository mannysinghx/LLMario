# Stage 8B.13 · Repeated prefill on a loaded model

Vortex 8B.13 increased median throughput by **7.4%** relative to 8B.12,
saving 142.8 ms per 2,000-token prompt at the median.
llama.cpp delivered 1.091× the throughput of 8B.13. All nine timed
prompts per configuration are included.

| Configuration | Median prefill (s) | Tokens/s | Median GPU (s) |
|---|---:|---:|---:|
| Vortex 8B.12 | 2.0760 | 963.4 | 2.0522 |
| Vortex 8B.13 | 1.9332 | 1034.6 | 1.9105 |
| llama.cpp b13132 | 1.7718 | 1128.8 | — |

## Median prefill by series

| Series | 8B.12 (s) | 8B.13 (s) | llama.cpp (s) | Vortex throughput change |
|---|---:|---:|---:|---:|
| 1 | 2.0171 | 1.8954 | 1.7476 | +6.4% |
| 2 | 2.1593 | 1.9118 | 1.7718 | +12.9% |
| 3 | 2.1516 | 2.4260 | 2.1133 | -11.3% |

The new kernel won the first two series and lost the third. In that
last series the three timed 8B.13 prompts took 2.140, 2.426 and 2.851 s.
All three configurations slowed down in that series. The cause is
uncertain, and the median gain should not be treated as guaranteed.
Median Vortex GPU duration fell by 142 ms across the full comparison,
close to the reduction in wall time. llama.cpp finished 161 ms sooner
than 8B.13 at the median.

Each process returned the same top token and reported log probability
after every full prefill. The two Vortex configurations agreed on both
measures at all 33 checkpoints after the last prompt of each series.
Both disagreed with llama.cpp on the top token at zero-based steps 4
and 30, also observed in [8B.12](RESIDENCY.md).

## What changed

The Stage 8B.13 Metal kernel `delta_rows128` computes four adjacent DeltaNet
state rows per SIMD group. All four reuse the query, key, decay and gate.
The grid uses 32 groups per head instead of 128. Each lane retains its four
columns of each row, the original FP32 reduction order and the same ownership
when a sequence switches state slots. A unit test compares both SIMD kernels
with the reference on interleaved sequences, including output, state and an
untouched slot.

The scheduler option `VORTEX_DELTA_ROWS=1` requires `VORTEX_SIMD_DELTA=1`.
It applies to prefill with 128-wide state and 32-lane SIMD. The previous
path remains the default. Single-token decode is unchanged.

### Kernel profile

One separate loaded-model profile per configuration measured the second
prompt with synchronization after each kernel. This distorts overall
throughput, so these measurements are excluded from the speed comparison.

| GPU work over one prompt | Calls | 8B.12 ms | 8B.13 ms |
|---|---:|---:|---:|
| DeltaNet recurrence | 120 | 184.08 | 84.55 |
| Large Q8 projections | 280 | 448.91 | 441.00 |
| Wide Q8 projections | 1,040 | 279.87 | 251.27 |
| Paired Q4_K gate | 96 | 272.59 | 278.50 |

DeltaNet took 54.1% less GPU time in this profile. Large Q8 remained
the most expensive individual kernel. Differences on unchanged kernels
illustrate the timing variation between runs.

## Protocol

Apple M4 Max, 64 GB. Docker remained up with the swap guard active.
Both engines opened the same two Qwen4-35B-A3B-UD-Q4_K_XL GGUF shards
and processed the same [2,000 token IDs](../real-qwen4/ids-dense-2000.txt).
llama.cpp b13132 (756aea708) offloaded 42/42 layers. Both used 2,048 context,
FP16 KV and chunks of 512, 512, 512 and 464 with a separate final token
per chunk for logits. Both Vortex configurations used all optimizations through
8B.12 including weight residency. Only the DeltaNet kernel selection varied.

Each series ran the three configurations sequentially, rotating their order.
Each process loaded once, warmed up with the entire prompt and processed
three more full prompts. Vortex started a new driver and sequence at
position zero, resetting recurrent state and KV visibility. llama.cpp
cleared sequence memory before each repeat. No prompt prefix was reused.
Setup, resets outside prefill, output checks and the final
[32 forced follow-up IDs](../real-qwen4/follow-dense-2000.txt) are excluded.
The results describe a repeated input with warm file and embedding caches.
The three prompts in a process share execution conditions.

## Reproduction

Run in vortex-engine on macOS 15 or newer with a static llama.cpp build.
Use a fresh output directory.

```sh
export L=/path/to/llama.cpp-b13132
export VORTEX_QWEN4_MODEL=/path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
VORTEX_BENCH_WARM=1 scripts/bench-grouped.sh target/warm
python3 -I scripts/summarize-warm.py target/warm > target/verified.json
```

[Raw timing and predictions](warm-runs.json) include the warmup at index
zero, setup, guard readings and input hashes. Base means 8B.12, group means
8B.13. [Separate profiles](warm-kernels.json) list per-kernel GPU seconds.
