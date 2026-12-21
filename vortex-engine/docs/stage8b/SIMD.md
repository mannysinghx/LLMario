# Stage 8B.3 and 8B.4 prefill on Apple M4 Max

The two new paths together raised median Vortex throughput by **83.9%** and
reduced the time to process 2,000 tokens by **2.227 seconds** (45.6%).
llama.cpp still finished 0.927 seconds sooner, with 1.54× the throughput.

| Metal configuration | Run 1 (s) | Run 2 (s) | Run 3 (s) | Median wall (s) | Median tok/s | Median GPU (s) |
|---|---:|---:|---:|---:|---:|---:|
| Vortex 8B.1–2 | 4.890565 | 4.868341 | 4.880300 | 4.880300 | 409.81 | 4.610 |
| Vortex 8B.1–4 | 2.629281 | 2.653431 | 2.655343 | 2.653431 | 753.74 | 2.364 |
| llama.cpp b13132 | 1.733040 | 1.726320 | 1.713858 | 1.726320 | 1158.53 | — |

## Comparison and limits

The baseline is a fresh run of the grouped path in the same release binary.
The [previous series](README.md) measured 379 tok/s under different memory
pressure. This comparison uses only the runs above.

The machine had 64 GB of memory. All three paths used the same two Unsloth
Qwen4-35B-A3B UD-Q4_K_XL GGUF shards (24,719,106,144 and 11,520,258,240 bytes),
[2,000 IDs](../real-qwen4/ids-dense-2000.txt), [32 forced follow-up IDs](../real-qwen4/follow-dense-2000.txt),
2,048 context and FP16 KV. llama.cpp 756aea708 offloaded all 42 layers.
Both harnesses split each 512, 512, 512, 464 chunk into a body and a final
logits-producing token and synchronized after each submission. Timings exclude
model loading and follow-up tokens. Each process started fresh. After a warmup
per path, order rotated through optimized/baseline/llama, baseline/llama/optimized,
llama/optimized/baseline. Docker stayed up. Every process ran under the swap
guard and system swap was 33,057 MiB at both ends of the timed series.

Both Vortex paths agreed on all 33 top tokens in each measured round. The maximum
absolute shift in top log probability was 0.050319. Both differed from llama.cpp
at positions 4 and 30 (zero-based). The forced continuation checks predictions
on the same history. It cannot establish free-running equivalence. In a separate
development run the initial Q8-only variant differed from baseline at position 30.
That variant used the earlier staging layout and is excluded from the timings.

## GPU profiles

| Kernel category | Grouped only (s) | Both additions (s) | New share |
|---|---:|---:|---:|
| Delta Rule including output gate and single-token fallback | 1.895 | 0.191 | 6.4% |
| Dense Q8_0 matrix multiplication | 1.434 | 1.050 | 35.3% |
| Grouped Q4_K, Q5_K and Q6_K projections | 0.872 | 1.068 | 35.9% |
| Other kernels | 0.570 | 0.668 | 22.4% |
| Total | 4.771 | 2.978 | 100% |

These are single profiles with a separate command buffer per call and
concurrency disabled. They locate expensive kernels. They cannot isolate each
optimization's end-to-end speedup. The recurrent kernels took about one tenth
as long. Dense Q8_0 and grouped expert projections together now account for
71% of profiled time. The next useful test is to compare tile shapes and
weight staging on these two paths under normal scheduling.

## What changed

- Stage 8B.3 gives each SIMD group one 128-column recurrent state row. Each
  lane holds four values and reduces its partial dot products across 32 lanes.
  On a sequence change the group saves the old slot and loads the new one.
  A second pass applies RMS normalization and the output gate in place.
- Stage 8B.4 stages Q8_0 weights and activations in 8 × 8 matrices for a
  64-feature × 32-token tile. Weights are transposed as they are decoded.
  Inputs and accumulators use FP32. The output path handles bias and edge tiles.
- Both changes apply to batches above 24 tokens on compatible Metal hardware.
  Short batches, other head sizes and other dense formats retain their original
  paths. The opt-in kernels can change floating-point rounding. The production
  Metal launch settings for the full optimized configuration are
  `VORTEX_GROUPED_MOE=1 VORTEX_SIMD_DELTA=1 VORTEX_SIMD_Q8=1`.

## How to repeat

From the Vortex workspace, with the static b13132 build and the same model pair:

```sh
L=/path/to/llama.cpp-b13132 \
VORTEX_QWEN4_MODEL=/path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
VORTEX_BENCH_SIMD=1 scripts/bench-grouped.sh target/bench8b34-repeat
```

For profiles, set `VORTEX_QWEN4_MODEL` to the same first shard and export it.
The direct backend harness uses `VORTEX_REAL_GROUPED` for the MoE setting.

```sh
P=docs/real-qwen4
for fast in 0 1; do
  VORTEX_REAL_GROUPED=1 VORTEX_SIMD_DELTA=$fast VORTEX_SIMD_Q8=$fast \
    "$P/run-real.sh" target/bench8b34-repeat profile-$fast \
    "$P/ids-dense-2000.txt" "$P/follow-dense-2000.txt" 512 1
done
```

The [timings, predictions, swap guard logs and kernel profiles](simd-runs.json)
use `base` for grouped only, `group` for grouped plus both SIMD paths, and
`llama` for llama.cpp. Index zero is a warmup. The two profiles are labeled
`before` and `packed`.
