# Stage 8B.7 on Apple M4 Max

Fusing expert gate, up and SwiGLU improved median Vortex prefill throughput
by **1.20%**, saving **29.7 ms** on 2,000 tokens. llama.cpp still delivered
**1.45×** the throughput and finished 769 ms sooner at the median.

| Configuration | Median wall time | Tokens/s at median time | Median GPU time |
|---|---:|---:|---:|
| Vortex through 8B.6 | 2.509 s | 797.14 | 2.131 s |
| Vortex through 8B.7 | 2.479 s | 806.69 | 2.099 s |
| llama.cpp b13132 | 1.711 s | 1,169.14 | — |

## Matched runs

On the 64 GB Mac, both engines used the same two Qwen4-35B-A3B-UD-Q4_K_XL
GGUF shards and [2,000 input IDs](../real-qwen4/ids-dense-2000.txt).
Both used a 2,048-token context, FP16 KV and chunks of 512, 512, 512 and
464 tokens with a separate last-token logits pass in each chunk.
llama.cpp (756aea708) offloaded 42/42 layers. Wall seconds exclude model
loading and subsequent prediction checks. Docker stayed running and all
processes passed the swap guard. Each series warmed up each configuration
once, then rotated execution order. Throughput is 2,000 divided by the
median of all six measured times.

| Round | 8B.6 | 8B.7 | llama.cpp |
|---|---:|---:|---:|
| A1 | 2.490486 | 2.466241 | 1.704943 |
| A2 | 2.497912 | 2.480248 | 1.705686 |
| A3 | 2.520053 | 2.478259 | 1.705671 |
| B1 | 2.542424 | 2.492394 | 1.746354 |
| B2 | 2.535372 | 10.838262 | 1.752302 |
| B3 | 2.367350 | 2.325767 | 1.715628 |

Fusion won five rounds by 0.7–2.0% in throughput. B2 remains in the data.
Its 8B.7 GPU timer recorded 2.231 s and the guard recorded flat swap usage.
The cause of the wall delay is unknown. The outlier makes mean latency
worse with fusion, so the small median gain does not establish a consistent
latency improvement.

Across six rounds, both Vortex configurations produced identical reported
top IDs and top log probabilities at all 33 positions using the same
[32 forced tokens](../real-qwen4/follow-dense-2000.txt). Both differed from
llama.cpp at zero-based positions 4 and 30. This checks the top prediction
under fixed history and leaves free generation and decode speed untested.

## Implementation

Set VORTEX_FUSED_MOE=1 alongside VORTEX_GROUPED_MOE=1,
VORTEX_ADAPTIVE_MOE=1, VORTEX_SIMD_DELTA=1, VORTEX_SIMD_Q8=1 and
VORTEX_WIDE_Q8=1 to reproduce the optimized scheduler configuration.
Fusion is opt-in. Compatible Q4_K, Q5_K and Q6_K expert pairs share an
activation tile and expert map, compute both projections and write the
SwiGLU product directly. Other pairs and decode retain the previous path.

Separate instrumented prompt profiles counted 96 Q4_K and 64 Q5_K fused
dispatches replacing 320 projections and 160 activations. Total dispatches
fell from 11,120 to 10,800. Q6_K fusion was exercised in the Metal unit
test. Profile timings are separate from the throughput runs.

## Reproduce

Use a static llama.cpp b13132 build and fresh output directories from
vortex-engine on macOS.

```sh
export L=/path/to/llama.cpp-b13132
export VORTEX_QWEN4_MODEL=/path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
export VORTEX_BENCH_FUSION=1
scripts/bench-grouped.sh target/fusion-a
scripts/bench-grouped.sh target/fusion-b
python3 -I scripts/summarize-grouped.py target/fusion-a target/fusion-b
```

[Run data](fusion-runs.json) includes input hashes, guard records, top
predictions and profiles. The base and group labels mean 8B.6 and 8B.7
respectively. Round zero denotes warmup.
