# Stage 8B.11 on Apple M4 Max

Vortex 8B.11 processed the 2,000-token prompt at **859.23 tokens/s**,
a 1.70% increase over 8B.10 that saved 39.6 ms at the median. llama.cpp delivered 1.337× the throughput
of 8B.11 and finished 587 ms sooner at the median.

| Configuration | Median wall s | Tokens/s at median wall | Median GPU s |
|---|---:|---:|---:|
| Vortex 8B.10 | 2.367212 | 844.88 | 1.993595 |
| Vortex 8B.11 | 2.327653 | 859.23 | 1.981069 |
| llama.cpp b13132 | 1.741097 | 1,148.70 | — |

## Full prefill comparison

Three series each began with one warmup per configuration. The execution
order rotated for the next three rounds. The table includes all nine
measured rounds. Vortex 8B.11 won five of nine pairs against 8B.10. The
median of the within-round throughput changes was +0.40%.
The per-series changes based on median times were +1.7%, +1.2%, -5.4%.
The last series favored 8B.10 in all three rounds. This variability
makes the end-to-end gain uncertain, so the new path remains opt-in.
The second series included an 8B.11 warmup of 10.884 s with 2.109 s of GPU
time. It is retained in the raw data and excluded like every other warmup.

| Round | 8B.10 s | 8B.11 s | llama.cpp s |
|---|---:|---:|---:|
| A1 | 2.367212 | 2.367616 | 1.712175 |
| A2 | 2.348280 | 2.327653 | 1.712462 |
| A3 | 2.412855 | 2.320165 | 1.703798 |
| B1 | 2.258456 | 2.241566 | 1.728215 |
| B2 | 2.286697 | 2.277566 | 1.741097 |
| B3 | 2.275114 | 2.247936 | 1.777416 |
| C1 | 2.458011 | 2.506099 | 1.763851 |
| C2 | 2.537317 | 2.681907 | 1.824416 |
| C3 | 3.129993 | 3.460268 | 2.665045 |

Both Vortex versions returned identical reported top IDs and top log
probabilities at all 33 checked positions in every round. Both differed
from llama.cpp at positions 4 and 30 (zero-based).

Separate profiles confirmed that 280 of the 1,320 wide Q8 calls moved
to the new kernel. The baseline profile ended with system swap 2,131 MiB
above the starting value. The guard's five-second checks recorded a peak
increase of 805 MiB while the process was running. The final reading came
after exit. Both profiles finished and are excluded from the timed results.
Swap readings were flat at 33,731.75 MiB across the 36 benchmark processes,
including warmups.

## Isolated Q8 projections

Median wall microseconds across 45 calls per configuration.

| Layer 0 projection | Input → output | 8B.10 | 8B.11 | llama.cpp | Vortex latency reduction |
|---|---:|---:|---:|---:|---:|
| QKV and gate | 2048 → 12288 | 2368.21 | 2192.33 | 2088.62 | 7.43% |
| SSM output | 4096 → 2048 | 994.12 | 884.46 | 809.79 | 11.03% |

8B.11 beat the previous Vortex kernel in all three series on both shapes.
The Vortex outputs matched bit for bit. Relative L2 differences against
GGML were 0.0203% and 0.0206%, respectively. These tests use the actual
weights and synthetic inputs. They isolate projection speed and do not
replay intermediate activations from the prompt.

## What changed

Stage 8B.11 adds a Metal Q8_0 kernel for bias-free 2,048 → 12,288
projections (combined QKV and gate) and 4,096 → 2,048 projections
(SSM output and attention output). A group of 128 threads computes 32
output features for 64 tokens. Each thread loads eight weights and two
activation fragments 32 tokens apart. This halves the number of output
rows per group compared with the 8B.10 wide kernel and reduces threadgroup
storage from 16 KiB to 12 KiB. FP32 dequantization and accumulation order
are unchanged.

Four SIMD groups each own 16 tokens. Complete groups write directly to
the output. A barrier protects reuse of the activation buffer for a partial
group at the end. A Metal test compares all output bits with the old kernel
at 13 lengths from 64 to 128, including padding beyond the valid output.

Enable `VORTEX_LARGE_Q8=1` with `VORTEX_SIMD_Q8=1` in the scheduler.
The new path defaults off. It requires at least 64 tokens, 32-lane SIMD
groups and support for 128 threads per group. Smaller batches, other
shapes, biased projections and decode follow existing paths.

## Protocol

All full-prompt tests used the same two Qwen4-35B-A3B-UD-Q4_K_XL GGUF
shards on a 64 GB M4 Max with Docker running and the swap guard enabled.
llama.cpp b13132 (756aea708) offloaded 42/42 layers. Inputs were the
same [2,000 token IDs](../real-qwen4/ids-dense-2000.txt), FP16 KV, a 2,048
context and 512/512/512/464 chunks. Each chunk submitted its last logits
token separately. Both Vortex configurations included all optimizations
through 8B.10. Only the large Q8 switch varied. Timing excludes load and
[32 forced follow-up IDs](../real-qwen4/follow-dense-2000.txt). The
comparison covers prefill and fixed-history predictions. It does not
measure decode speed or free generation.

The isolated test uses layer 0 weights from the same GGUF and 511
deterministic synthetic activation rows. Each series runs llama.cpp's
GGML Metal graph first, then Vortex's old and new projections. Each
variant warms up three times before 15 measured calls. Each wall timer
includes submission and synchronization with inputs resident. Separate
GPU profiles of the full model serialize dispatches and are used to
check kernel selection only.

## Reproduction

Run from vortex-engine on macOS with a static llama.cpp b13132 build
and fresh directories.

```sh
export L=/path/to/llama.cpp-b13132
export VORTEX_QWEN4_MODEL=/path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
for i in 1 2 3; do scripts/bench-matmul.sh target/micro$i; done
python3 -I scripts/summarize-matmul.py target/micro1 target/micro2 target/micro3 >target/large-micro.json
export VORTEX_BENCH_LARGE=1
for i in a b c; do scripts/bench-grouped.sh target/full-$i; done
python3 -I scripts/summarize-grouped.py target/full-a target/full-b target/full-c
```

[Isolated measurements](large-micro.json) include all projection samples
in microseconds. [Prefill measurements](large-runs.json) include hashes
of the input files, predictions, swap guard records and profiles. Base
and group correspond to 8B.10 and 8B.11, respectively. The profiles
follow the same order. Round zero is warmup.
