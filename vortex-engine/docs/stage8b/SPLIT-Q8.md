# Stage 8B.14 · Direct Q8 projection into QKV and gate buffers

**8B.14 did not close the gap to llama.cpp.** Keep the new path opt-in.
Switching paths on a single loaded Vortex backend gave a small paired
gain, but all three series with separate processes favored 8B.13.
The results do not establish a reliable end-to-end speedup.

Median throughput fell **9.9%** from 8B.13 to 8B.14 in the three-way test.
The corresponding change in prefill time was +220.2 ms per 2,000 tokens.
llama.cpp delivered 1.123× the throughput of 8B.13 and 1.246× that
of 8B.14 in the current comparison. The previous session's [9.1% lead](WARM.md)
is historical. All nine timed prompts per configuration are included.

| Configuration | Median prefill (s) | Tokens/s | Median GPU (s) |
|---|---:|---:|---:|
| Vortex 8B.13 | 2.0119 | 994.1 | 1.9721 |
| Vortex 8B.14 | 2.2320 | 896.0 | 2.1938 |
| llama.cpp b13132 | 1.7912 | 1116.5 | — |

## Median prefill by series

| Series | 8B.13 (s) | 8B.14 (s) | llama.cpp (s) | Vortex throughput change |
|---|---:|---:|---:|---:|
| 1 | 1.9428 | 2.3080 | 1.6802 | -15.8% |
| 2 | 2.1842 | 2.1985 | 1.8191 | -0.7% |
| 3 | 1.9211 | 2.2320 | 1.8122 | -13.9% |

Each process reproduced its first-token prediction and reported log
probability on every pass. Both versions of Vortex matched each other on
both measures at all 33 checkpoints after the final prompt of each
series. Both differed from llama.cpp on the top token at zero-based
steps 4 and 30, as in the previous stage. These checks cover a forced
sequence. They do not measure free generation or decode speed.

## Same-process Vortex check

A separate process kept the model, backend and buffers loaded. It warmed
up each path once, then ran eight adjacent pairs, alternating which
version went first. Only the split switch changed. Each prompt started
at position zero. These timings are separate from the comparison above.

8B.14 won 6 of 8 pairs. The median within-pair throughput change was
+2.7% and the median change in latency was -58.6 ms. Each pass
reproduced the first prediction. The final 33 checkpoints matched the
three-way comparison. See [paired timings](split-q8-paired.json).

The two comparisons use different controls. Alternating paths keeps the
same allocations and reduces time between observations. It helps isolate
the switch, but it has no llama.cpp run in that process. The three-way
comparison includes variability across processes. For example, 8B.13
varied from 1.890 to 2.806 seconds within series 1. The source of the
variation is unresolved.

## Implementation

The previous path wrote a joined 12,288-feature projection, then launched
a separate copy to form QKV and the gate. The new Metal kernel chooses the
destination once per 32-feature tile and writes each result at its final
token stride. It shares the original 32×64 tile math, dequantization,
accumulation order and partial-token stores. It avoids one intermediate
write and read per output element. It retains the joined allocation for
fallback calls, so this change does not reduce reserved memory.

Enable `VORTEX_SPLIT_Q8=1` alongside `VORTEX_LARGE_Q8=1` and
`VORTEX_SIMD_Q8=1`. The path is opt-in. It requires joined Q8_0 weights
with a supported large shape, aligned 32-feature boundaries, at least
64 tokens, 32-lane SIMD and support for 128 threads per group. Other
paths, including standalone output projections and decode, retain their
previous behavior. A Metal test checks both outputs bit for bit at
13 lengths with two split positions, including untouched padding.

Exploratory tests of alternate loads, transposes, double buffering,
unrolling and fixed matrix dimensions did not show a consistent benefit
for the large Q8 arithmetic. The retained change targets the extra copy.

## GPU profiles

| Prefill kernel | 8B.13 calls | 8B.14 calls | 8B.13 ms | 8B.14 ms |
|---|---:|---:|---:|---:|
| large_q8 | 280 | 160 | 453.70 | 130.06 |
| split_q8 | 0 | 120 | — | 273.63 |
| split_columns | 480 | 360 | 46.33 | 1.44 |

One separate profile per version timed the second prompt with serialized
kernel dispatch. The 120 missing copies correspond to 30 layers across
four prompt bodies. The 160 remaining large Q8 calls include SSM and
attention output. Other GPU timings varied too, so only the unprofiled
runs above measure overall throughput.

## Protocol

Apple M4 Max, 64 GB. Docker stayed running and the swap guard was enabled.
The same two Qwen4-35B-A3B-UD-Q4_K_XL GGUF shards and
[2,000 token IDs](../real-qwen4/ids-dense-2000.txt) were used throughout.
llama.cpp b13132 (756aea708) offloaded 42/42 layers. Both engines used FP16 KV,
2,048 context and chunks of 512/512/512/464 tokens, each with its final
logits-producing token submitted separately. All Vortex switches through
8B.13 were enabled for both paths.

The three configurations rotated order in three series. Each process
loaded once, warmed up with the whole prompt and ran three timed repeats.
A fresh Vortex sequence at position zero resets recurrent state and KV
visibility. llama.cpp clears sequence memory. All tokens were recomputed
each time. Timing excludes model loading, checks and
[32 forced follow-up IDs](../real-qwen4/follow-dense-2000.txt).
Measurements within each loaded process share conditions.

## Reproduction

From vortex-engine on macOS 15 or newer with a static llama.cpp build,
choose a fresh output directory.

```sh
export L=/path/to/llama.cpp-b13132
export VORTEX_QWEN4_MODEL=/path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
VORTEX_BENCH_SPLIT_Q8=1 scripts/bench-grouped.sh target/split-q8
python3 -I scripts/summarize-warm.py target/split-q8 1 > target/verified.json
```

[Raw measurements](split-q8-runs.json) include warmups at index zero,
input hashes, predictions, GPU time and swap logs. Base means 8B.13 and
group means 8B.14. [GPU profiles](split-q8-kernels.json) include the
separate per-kernel timing runs.

To reproduce the same-process cross-check with the model path above,
run the integration test through the same swap guard.

```sh
P=docs/real-qwen4
export VORTEX_REAL_GROUPED=1 VORTEX_SIMD_DELTA=1 VORTEX_SIMD_Q8=1
export VORTEX_WIDE_Q8=1 VORTEX_ADAPTIVE_MOE=1 VORTEX_FUSED_MOE=1
export VORTEX_TOKEN_MAJOR_ATTENTION=1 VORTEX_NARROW_Q8=1 VORTEX_PAIRED_GATE=1
export VORTEX_LARGE_Q8=1 VORTEX_RESIDENT_WEIGHTS=1 VORTEX_DELTA_ROWS=1
export VORTEX_REAL_BACKEND=metal VORTEX_REAL_CONCURRENCY=1 VORTEX_REAL_ADVICE=1
export VORTEX_REAL_CONTEXT=2048
VORTEX_REAL_SPLIT_ABBA=1 VORTEX_REAL_REPEATS=18 "$P/run-real.sh" target/split-check abba \
  "$P/ids-dense-2000.txt" "$P/follow-dense-2000.txt" 512 0
```
