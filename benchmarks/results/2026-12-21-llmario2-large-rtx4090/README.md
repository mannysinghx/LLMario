# LLMario2 2.3.0 Beta 1 · Large models on the GeForce RTX 4090

On one GeForce RTX 4090, LLMario2 generated 50.84 tokens/s with Qwen3.5-27B and 194.47 tokens/s with Qwen3.5-35B-A3B. That’s 16.36× and 10.81× the respective CPU speeds on the same host.

| Qwen3.5 Q4_K_M | Device | GPU layers | Launch | First text | 128 tokens | Tokens/s | Decode ratio |
|---|---|---:|---:|---:|---:|---:|---:|
| 27B | 3955WX | 0 | 15.75 s | 3966.5 ms | 44.837 s | 3.11 | 1.00× |
| 27B | RTX 4090 | 65 | 7.28 s | 168.2 ms | 2.675 s | 50.84 | 16.36× |
| 35B-A3B | 3955WX | 0 | 18.39 s | 697.5 ms | 7.757 s | 17.99 | 1.00× |
| 35B-A3B | RTX 4090 | 41 | 8.55 s | 75.5 ms | 0.728 s | 194.47 | 10.81× |

## Scope and method

LLMario2 portable on Linux x86_64 used llama.cpp b13132 CUDA 12.8 and NVIDIA driver 595.112.13. Both models ran on one RunPod machine with a 24 GB RTX 4090 and AMD Ryzen Threadripper PRO 3955WX 16-Cores using 6 inference threads.

- The same worker served both routes. CPU mode forced zero layers on GPU. Accelerator runs required the requested device, no fallback and a positive layer count in the startup log.
- Each model ran CPU, GPU, GPU, CPU. Each fresh launch had an arithmetic warmup followed by three uncached writing prompts with a 4,096-token context, temperature zero and a 128-token cap. The second pass reversed prompt order. All 24 sampled replies reached the cap. This measures speed only.
- First visible text and total request time exclude launch. Decode speed estimates the remaining 127 tokens divided by the time from first visible text to stream completion. The median uses six samples per device and model. Launch figures use two launches, including any filesystem cache effects.
- These are single-host observations for each model. RunPod allocation, CPU contention, context, quantization and model size can affect performance. The ratios compare devices within LLMario2 using llama.cpp. They do not compare LLMario2 against a competing app.


## Evidence

[24 timing samples](Samples.csv) · [27B](Linux-RTX-4090-27B.json) · [35B-A3B](Linux-RTX-4090-35B.json)

The JSON records reproduce the rounded timings from the container logs. Ratios use medians calculated from those samples. The 35B-A3B run came first. The [35B-A3B model](https://huggingface.co/Qwen/Qwen3.5-35B-A3B) activates 3B parameters per token. The [27B model](https://huggingface.co/Qwen/Qwen3.5-27B) is dense.

Run `bash run_gpu_benchmark.sh nvidia 35b 27b` in a disposable Linux container with CUDA, Python 3.11+ and sufficient disk space. The [launcher](https://github.com/mannysinghx/LLMario/blob/420f306beb96dbc5daff3615b00e6ba99cab4ee1/LLMario2/run_gpu_benchmark.sh) pins the [harness](https://github.com/mannysinghx/LLMario/blob/626077a7e2ca495c1389c416a9bd83557ec276f5/LLMario2/benchmark_linux_gpu.py), model revisions and SHA-256 checksums.
