# Stage 8B.10 on Apple M4 Max

Vortex 8B.10 processed the 2,000-token prompt at **838.66 tokens/s**,
a 4.48% increase over 8B.9 that saved 107 ms at the median. llama.cpp delivered 1.320× the throughput
of 8B.10 and finished 578 ms sooner at the median.

| Configuration | Median wall s | Tokens/s at median wall | Median GPU s |
|---|---:|---:|---:|
| Vortex 8B.9 | 2.491717 | 802.66 | 2.161936 |
| Vortex 8B.10 | 2.384762 | 838.66 | 2.072514 |
| llama.cpp b13132 | 1.806350 | 1,107.21 | — |

## Full prefill comparison

Three series each began with one warmup per configuration. The execution
order rotated for the next three rounds. The table includes all nine
measured rounds. Vortex 8B.10 won seven of nine pairs against 8B.9. The
median of the within-round throughput changes was +3.75%.
The per-series changes based on median times were +3.1%, +4.5%, +5.4%.
Use this session's baseline because host conditions varied across sessions.

| Round | 8B.9 s | 8B.10 s | llama.cpp s |
|---|---:|---:|---:|
| A1 | 2.337115 | 2.252687 | 1.702540 |
| A2 | 2.300277 | 2.266967 | 1.708708 |
| A3 | 2.338181 | 2.265783 | 1.719512 |
| B1 | 2.660132 | 2.384762 | 1.838593 |
| B2 | 2.491717 | 2.366165 | 1.790548 |
| B3 | 2.358215 | 2.745411 | 2.292387 |
| C1 | 2.671323 | 2.453368 | 1.826217 |
| C2 | 2.520195 | 2.535448 | 1.834584 |
| C3 | 2.678430 | 2.565277 | 1.806350 |

Both Vortex versions returned identical reported top IDs and top log
probabilities at all 33 checked positions in every round. Both differed
from llama.cpp at positions 4 and 30 (zero-based).

A separate instrumented run per version confirmed that all 96 Q4_K and
64 Q5_K fused dispatches used the new kernels with the switch enabled.
Q4_K went from 279.7 to 291.0 ms and Q5_K from 189.3 to 165.1 ms.
The profiles serialize calls and include other sources of variation.
Only the isolated tests below alternate kernels on identical resident data.

## What changed

In both Q4_K and Q5_K, each packed byte supplies low and high nibbles
for adjacent 32-column sub-blocks. The two new Metal kernels load those
bytes once, unpack both scale/minimum pairs, and process 64 columns in
two ordered 32-column steps. Q5_K also reuses the high-bit data.
The previous FP32 multiply-accumulate order, expert map, SwiGLU and
scatter are unchanged.

The scheduler switch is `VORTEX_PAIRED_GATE=1` with grouped, adaptive
and fused MoE enabled. The switch defaults off. Matching Q4_K and Q5_K
expert gate and up matrices use the new path on compatible devices.
Q6_K, mixed formats, decode and down projections retain their existing
paths. The Metal regression test exercises nonuniform expert counts,
partial tiles, independent offsets and padded expert strides.

## Isolated fused gate, up and SwiGLU

Median GPU time per dispatch, in microseconds.

| Format | Routing | 8B.9 | 8B.10 | Time saved |
|---|---|---:|---:|---:|
| Q4_K | Balanced | 2,762.92 | 2,488.77 | 9.92% |
| Q4_K | Skewed | 3,108.50 | 2,789.90 | 10.25% |
| Q5_K | Balanced | 3,128.50 | 2,736.44 | 12.53% |
| Q5_K | Skewed | 3,575.25 | 3,042.56 | 14.90% |

Both Vortex paths used the same layer 0 and layer 24 weights from Qwen4
shard one, synthetic 511×2048 activations and a shared map of eight expert
choices per token. Balanced routing spreads choices across 256 experts.
Skewed routing restricts every other token to the first 32 experts.
The timer excludes map construction. Each of three series alternated the
two kernels, with four warmup pairs and 20 measured pairs per case. The
first pair in each case matched bit for bit across the entire output.

The [previous isolated benchmark](NARROW.md) timed single gate projections
including grouping. Those timings cannot be compared directly to this
fused dispatch. The llama.cpp comparison here covers full prompt prefill.

## Protocol and reproduction

M4 Max, 64 GB, Docker running and swap guard enabled. All engines loaded
the same two Qwen4-35B-A3B-UD-Q4_K_XL GGUF shards and the same
[2,000 prompt IDs](../real-qwen4/ids-dense-2000.txt). Both used FP16 KV,
2,048 context, chunks of 512/512/512/464 and separate submission of the
last logits token of each chunk. llama.cpp b13132 (756aea708) offloaded
42/42 layers. Both Vortex configurations enabled optimizations through
8B.9. Only paired gate decoding changed. Timers exclude load and the
[32 forced follow-up IDs](../real-qwen4/follow-dense-2000.txt). These
checks cover fixed-history predictions and prefill speed. They do not
measure free generation or decode throughput.

Run from vortex-engine with a static llama.cpp build on macOS.

```sh
export L=/path/to/llama.cpp-b13132
export VORTEX_QWEN4_MODEL=/path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
for i in 1 2 3; do scripts/bench-gates.sh target/gates$i; done
python3 -I scripts/summarize-gates.py target/gates1 target/gates2 target/gates3 >target/gates.json
export VORTEX_BENCH_GATE=1
for i in a b c; do scripts/bench-grouped.sh target/full-$i; done
python3 -I scripts/summarize-grouped.py target/full-a target/full-b target/full-c
```

[Isolated GPU samples](gate-micro.json) include all measured dispatches.
[Full prefill samples](gate-runs.json) include input hashes, predictions,
guard records and two separate profiles. Base and group mean 8B.9 and
8B.10 respectively. The profiles use the same order. Round zero is warmup.
