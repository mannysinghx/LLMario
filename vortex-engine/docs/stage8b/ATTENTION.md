# Stage 8B.8 on Apple M4 Max

**No reliable end-to-end speedup.** Changing paged attention scheduling
saved 5.14 ms at the median (+0.22% throughput), but won only two of six
paired rounds. The two series gave opposite outcomes (−4.80% and +0.85%
throughput). Keep the feature opt-in. llama.cpp delivered 37.5% higher
throughput and finished 642 ms sooner at the median.

| Configuration | Median wall | Tokens/s at median wall | Median GPU |
|---|---:|---:|---:|
| Vortex 8B.7 | 2.359419 s | 847.67 | 2.096274 s |
| Vortex 8B.8 | 2.354276 s | 849.52 | 2.090153 s |
| llama.cpp b13132 | 1.712137 s | 1,168.13 | — |

The paired baseline matters here. The same 8B.7 configuration measured
806.69 tokens/s in the [previous benchmark](FUSION.md). Comparing across
sessions would overstate the effect of this change.

| Round | 8B.7 wall s | 8B.8 wall s | llama.cpp wall s |
|---|---:|---:|---:|
| A1 | 2.561462 | 11.032905 | 1.715120 |
| A2 | 2.336555 | 2.473739 | 1.711659 |
| A3 | 2.354888 | 2.355181 | 1.711811 |
| B1 | 2.372040 | 2.343923 | 1.716783 |
| B2 | 2.352358 | 2.353371 | 1.710146 |
| B3 | 2.363949 | 2.343442 | 1.712462 |

A1 remains in the results. The 8B.8 GPU timer recorded 2.231 s and
sampled swap stayed flat. The cause of the extra wall time is unresolved.
Both Vortex versions agreed exactly on reported top IDs and top log
probabilities at all 33 positions in every round. Both differed from
llama.cpp on the top ID at zero-based positions 4 and 30.

## Choosing the kernel

Median accumulated GPU milliseconds across three separately instrumented
prefills per configuration follow. Each profile serializes dispatches
for timing, so the numbers do not add up to a normal prefill wall time.

| Kernel group | Calls per prompt | 8B.7 ms | 8B.8 ms |
|---|---:|---:|---:|
| Dense Q8 | 1,640 | 964.65 | 1,018.06 |
| Fused gate/up and adaptive expert projections | 320 | 845.02 | 903.89 |
| Paged attention | 140 | 185.43 | 177.46 |
| Attention combine | 140 | 14.59 | 13.76 |

Combined attention fell from 200.02 to 191.22 ms at the median (4.4%).
It won two of three profiles. The paired savings were 8.80, 2.12 and
−2.48 ms. Even the unchanged dense Q8 kernel varied from 831 to 1,248 ms.
These profiles identify where time goes, with substantial run-to-run noise.
In the median 8B.7 profile the two projection groups together took 67.4%
of summed kernel time, compared with 7.4% for attention.

Two experimental Q8 kernels failed screening. A four-SIMD-group tile
regressed to 10.36 s wall time, and staging contiguous weights with a
transposed load showed no clear win. A vectorized attention variant also
failed to improve the profile. Those variants are excluded from the final
implementation and timed comparison.

Stage 8B.8 keeps the 8B.7 matrix kernels and changes the threadgroup order
in Metal paged attention. Adjacent groups along X now process different
queries for the same head and 64-position segment. This lets queries from
one sequence reuse cached K/V pages. Each query still uses its own block
table, causal limit and sparse selections. The partial output layout and
summation order stay the same. Single-token calls retain the old grid.

The Metal regression test compares all partial output bits across a
noncontiguous block table with four query heads, two KV heads and three
different context lengths. It includes a complete segment and tails of
1, 16 and 23 positions.

## Measurement protocol

Apple M4 Max, 64 GB. Both engines read the same two shards of
Qwen4-35B-A3B-UD-Q4_K_XL and the same [2,000 token IDs](../real-qwen4/ids-dense-2000.txt).
llama.cpp b13132 (756aea708) offloaded all 42 layers. Both engines used a
2,048-token context, FP16 KV and 512/512/512/464 chunks with each final
logits token submitted separately. The timer excludes model loading and
the [32 forced follow-up IDs](../real-qwen4/follow-dense-2000.txt).
These comparisons cover prefill and top predictions under a fixed history.
They do not measure free generation or decode throughput.

Two series each warmed up all three configurations once and then rotated
the order over three timed rounds. The table includes every measured round.
Throughput is 2,000 divided by median wall seconds. Docker remained up
and the swap guard monitored each process.

## Reproduce

From vortex-engine on macOS with a static llama.cpp b13132 build, use
fresh output directories.

```sh
export L=/path/to/llama.cpp-b13132
export VORTEX_QWEN4_MODEL=/path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
export VORTEX_BENCH_ATTENTION=1
scripts/bench-grouped.sh target/attention-a
scripts/bench-grouped.sh target/attention-b
python3 -I scripts/summarize-grouped.py target/attention-a target/attention-b
```

The benchmark enables all through-8B.7 optimizations for both Vortex
configurations. The scheduler switch is `VORTEX_TOKEN_MAJOR_ATTENTION=1`
and defaults off. In the [run data](attention-runs.json), base means
8B.7, group means 8B.8 and round zero is warmup.
