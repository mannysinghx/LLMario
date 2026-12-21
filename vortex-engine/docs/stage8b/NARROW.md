# Stage 8B.9 on Apple M4 Max

The narrow Q8 kernel cut isolated projection latency by 34%. The full
2,000-token benchmark was much noisier. Across the nine rounds, median
prefill throughput fell **15.11%** versus 8B.8. Vortex 8B.9
won 7 of nine pairs against 8B.8, with a median paired throughput
change of +2.94%. llama.cpp delivered 1.498×
the median throughput of 8B.9.

| Configuration | Median wall s | Tokens/s at median wall | Median GPU s |
|---|---:|---:|---:|
| Vortex 8B.8 | 2.920940 | 684.71 | 2.460486 |
| Vortex 8B.9 | 3.440767 | 581.27 | 3.091546 |
| llama.cpp b13132 | 2.297664 | 870.45 | — |

## Full prefill comparison

Each series had one warmup per configuration, then three rounds rotating
execution order. A third series was added after large swings in the first
two. All nine measured rounds are included. The per-series throughput
changes were -9.3%, +16.3%, +2.9%.
The median paired change compares the engines within each round.
The table takes each engine’s median independently. The two losses in A3
and C1 took 0.81 and 2.33 seconds longer than their respective baselines.
Those runs moved the middle observation for 8B.9 above the 8B.8 median.
The full-prompt figures are descriptive. The spread is too large to
attribute the measured percentage to the kernel alone.

| Round | 8B.8 s | 8B.9 s | llama.cpp s |
|---|---:|---:|---:|
| A1 | 3.120021 | 3.033866 | 2.208922 |
| A2 | 3.858021 | 3.440767 | 3.631955 |
| A3 | 2.920940 | 3.726397 | 3.008090 |
| B1 | 2.363320 | 2.308648 | 2.297664 |
| B2 | 6.786737 | 5.550910 | 3.918198 |
| B3 | 5.601451 | 4.817788 | 3.294400 |
| C1 | 2.597364 | 4.922735 | 1.710684 |
| C2 | 2.372938 | 2.304154 | 1.713131 |
| C3 | 2.374211 | 2.306502 | 1.717128 |

Both engines loaded the same two Qwen4-35B-A3B-UD-Q4_K_XL GGUF shards
on the 64 GB Mac, using [identical prompt IDs](../real-qwen4/ids-dense-2000.txt),
2,048 context, FP16 KV and 512/512/512/464 chunks. Each chunk submitted
its last logits token separately. llama.cpp 756aea708 offloaded all 42
layers. Both Vortex configurations had the optimizations through 8B.8
enabled. The only switch changed was narrow Q8. Separate serialized
profiles verified that 320 of 1,640 dense Q8 calls moved to the new kernel.
Docker stayed running and the swap guard monitored each benchmark process.

Times exclude model loading and the [32 forced follow-up IDs](../real-qwen4/follow-dense-2000.txt).
The Vortex versions agreed exactly on all 33 reported top IDs and top log
probabilities in all nine rounds. Both differed from llama.cpp at positions
4 and 30 (zero-based). This check covers a fixed history and prefill speed.
It does not establish free-generation equivalence or decode throughput.

## Isolated Metal projections

The 8,192-input, 260-output Q8 projection showed the largest proportional
Q8 shortfall in screening. Its 64×64 tile scheduled 40 threadgroups at 511
tokens, with only four valid features in the last 64-row tile. Stage 8B.9
uses a 32×32 tile with 128 threads, scheduling 144 groups and reducing
padded output rows from 60 to 28. It retains FP32 dequantization, inputs,
accumulation and the original reduction order. All output bits on this
tensor matched the prior kernel in each series.

The new kernel reduced the targeted median latency by **34.0%** versus
8B.8 and **12.9%** versus llama.cpp. The three individual series measured
459, 425 and 444 µs for the new path versus 691, 652 and 673 µs for the old
one. The rest of the projections use unchanged kernels.

| Qwen4 projection | Input → output | Type | llama.cpp µs | Vortex µs |
|---|---:|---|---:|---:|
| QKV and gate | 2048 → 12288 | Q8_0 | 2116 | 2359 |
| SSM output | 4096 → 2048 | Q8_0 | 838 | 986 |
| HC attention down/inject | 8192 → 260 | Q8_0 | 511 | **675 → 445** |
| HC attention up | 256 → 8192 | Q8_0 | 302 | 330 |
| Shared gate | 2048 → 512 | Q8_0 | 242 | 276 |
| Expert gate, layer 0 | 2048 → 512 | Q4_K | 1396 | 1680 |
| Expert gate, layer 24 | 2048 → 512 | Q5_K | 1708 | 2010 |
| Expert down, layer 0 | 512 → 2048 | Q5_K | 1840 | 1848 |
| Expert down, layer 16 | 512 → 2048 | Q6_K | 1862 | 1837 |

The table reports median synchronized wall microseconds over 45 measured
calls per variant, three series of 15 after three warmups each. Both
backends read the same quantized bytes from shard one into resident Metal
buffers. Timing includes dispatch and synchronization, plus expert grouping
where applicable. llama.cpp used its GGML Metal graph with MUL_MAT or
MUL_MAT_ID. Vortex used a fresh Metal pass. The two harnesses run separately,
GGML first. Absolute latencies include framework overhead.

Each test uses 511 synthetic activation rows to match the body of a full
prompt chunk. Expert tests use identical deterministic choices of eight
distinct experts per token across 256 experts. The gate test times one
projection independently. In actual prefill Vortex fuses gate, up and
SwiGLU, and real routing can be more uneven. The largest relative L2
difference against GGML across all outputs was 0.233% on the Q4_K gate.
These synthetic tests isolate the operators and do not replay prompt states.

## Reproduce

Run from vortex-engine on macOS with a static llama.cpp b13132 build.
Use a fresh output directory for each series.

```sh
export L=/path/to/llama.cpp-b13132
export VORTEX_QWEN4_MODEL=/path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
for i in 1 2 3; do scripts/bench-matmul.sh target/micro$i; done
python3 -I scripts/summarize-matmul.py target/micro1 target/micro2 target/micro3 >target/matmul.json
export VORTEX_BENCH_NARROW=1
scripts/bench-grouped.sh target/narrow-a
scripts/bench-grouped.sh target/narrow-b
scripts/bench-grouped.sh target/narrow-c
python3 -I scripts/summarize-grouped.py target/narrow-a target/narrow-b target/narrow-c
```

Set `VORTEX_NARROW_Q8=1` alongside `VORTEX_SIMD_Q8=1` for scheduler use.
The path is opt-in for Q8_0 projections with up to 320 rows, at least
4,096 columns divisible by 32, and at least 64 tokens on compatible Metal
hardware. The measured shape was 260×8192. Other qualifying shapes have
not been performance-tested.

[Isolated samples](matmul-runs.json) include tensor metadata, per-call
microseconds and numerical errors. [Prefill samples](narrow-runs.json)
include prompt file hashes, individual times, guard records and separate
profiles. Base and group are 8B.8 and 8B.9 respectively. Round zero is
warmup. The two profiles follow the same order.
