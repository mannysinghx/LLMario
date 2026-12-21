# Vortex and llama.cpp · Qwen4 prefill on Metal

20 December 2026 · Apple M4 Max · 64 GB unified memory

Across nine timed prompts per configuration, llama.cpp delivered **12.3% more
tokens per second than Vortex 8B.13** and **24.6% more than 8B.14**. The
8B.14 change writes the combined Q8 projection directly into the QKV and gate
buffers. It removed 120 copy passes per prompt, but throughput fell 9.9% in
this comparison. The optimization remains opt-in.

| Engine configuration | Median prefill | Tokens/s |
|---|---:|---:|
| Vortex 8B.13 | 2.012 s | 994.1 |
| Vortex 8B.14 | 2.232 s | 896.0 |
| llama.cpp b13132 | 1.791 s | 1,116.5 |

## How the comparison worked

These are direct engine measurements on the Vortex development branch.
They exclude the LLMario gateway, model loading and decode. Both engines
used the same two Qwen4-35B-A3B-UD-Q4_K_XL GGUF shards, the same
[2,000 input token IDs](https://github.com/mannysinghx/LLMario/blob/2c321d220295cdb4060cb0272ef9b8d6db66d69a/vortex-engine/docs/real-qwen4/ids-dense-2000.txt),
a 2,048-token context and FP16 KV. llama.cpp offloaded all 42 layers to Metal.

Three series rotated the engine order. Each process loaded once, warmed up
once and processed the complete prompt three more times with sequence
state reset and no prefix reuse. Throughput is 2,000 divided by the median
of the nine prefill times. The [metrics file](metrics.json) includes all
timed samples, input hashes and source revisions.

## Why the new kernel stays opt-in

8B.13 won all three series. Timing varied even within a process. In a
[separate Vortex-only check](https://github.com/mannysinghx/LLMario/blob/2c321d220295cdb4060cb0272ef9b8d6db66d69a/vortex-engine/docs/stage8b/split-q8-paired.json) that held the
backend and buffers fixed and alternated which version went first, 8B.14
won six of eight pairs with a median within-pair throughput gain of 2.7%.
This smaller test isolates the switch more closely, but it does not
establish a repeatable overall speedup or measure llama.cpp.

Both Vortex paths produced identical top tokens and reported top log
probabilities at all 33 checkpoints after the last prompt in each series.
Both differed from llama.cpp on the top token at steps 4 and 30, counting
from zero. The test used a fixed continuation and did not assess answer quality.

## Reproduce and inspect

Check out [Vortex 2c321d2](https://github.com/mannysinghx/LLMario/tree/2c321d220295cdb4060cb0272ef9b8d6db66d69a/vortex-engine)
and follow the [build and run instructions](https://github.com/mannysinghx/LLMario/blob/2c321d220295cdb4060cb0272ef9b8d6db66d69a/vortex-engine/docs/stage8b/SPLIT-Q8.md#reproduction).
The [raw runs](https://github.com/mannysinghx/LLMario/blob/2c321d220295cdb4060cb0272ef9b8d6db66d69a/vortex-engine/docs/stage8b/split-q8-runs.json) include warmups, predictions and
swap guard readings. The [kernel profiles](https://github.com/mannysinghx/LLMario/blob/2c321d220295cdb4060cb0272ef9b8d6db66d69a/vortex-engine/docs/stage8b/split-q8-kernels.json)
were collected separately and excluded from the timed comparison.
