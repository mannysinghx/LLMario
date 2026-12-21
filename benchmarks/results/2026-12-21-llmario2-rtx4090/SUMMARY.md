# LLMario2 2.3.0 Beta 1 · GeForce RTX 4090

On Qwen3.5 9B Q4_K_M, LLMario2 portable generated 141.92 tokens/s on an NVIDIA GeForce RTX 4090 versus 11.88 tokens/s on the same host's AMD EPYC 7452 CPU. The 11.94× ratio describes median decode speed. The median time from request to completed 128-token reply fell from 11.635 seconds to 1.010 seconds (11.52×).

| Model | Device | GPU layers | Launch | First text | 128 tokens | Tokens/s | Decode ratio |
|---|---|---:|---:|---:|---:|---:|---:|
| 9B | EPYC 7452 | 0 | 6.47 s | 933.2 ms | 11.635 s | 11.88 | 1.00× |
| 9B | RTX 4090 | 33 | 4.17 s | 114.8 ms | 1.010 s | 141.92 | 11.94× |
| 0.8B | EPYC 7B13 | 0 | 1.39 s | 101.5 ms | 1.608 s | 84.36 | 1.00× |
| 0.8B | RTX 4090 | 25 | 1.70 s | 39.0 ms | 0.273 s | 543.25 | 6.44× |

## Scope and method

These measurements cover LLMario2 portable on Linux x86_64 using an external llama.cpp b13132 CUDA 12.8 worker, NVIDIA driver 595.112.13. No Windows Vulkan or AMD GPU performance is inferred. Each model ran on a separate RunPod host with one RTX 4090. The 9B test used 10 inference threads on an AMD EPYC 7452. The 0.8B test used 12 on an EPYC 7B13. The two model baselines are independent.

- The same worker served both routes. CPU mode forced zero layers on GPU. Accelerator runs required the requested device, no fallback and a positive layer count in the startup log.
- Each host ran CPU, GPU, GPU, CPU. Each fresh launch had an arithmetic warmup followed by three uncached writing prompts with a 4,096-token context, temperature zero and a 128-token cap. The second pass reversed prompt order. All 24 sampled replies reached the cap. This measures speed, not response quality.
- First visible text and total request time exclude launch. Decode speed estimates the remaining 127 tokens divided by the time from first visible text to stream completion. The median uses six samples per device and model. Launch figures use two launches, including any filesystem cache effects. GPU launch took longer on 0.8B.
- These are single-host observations for each model. RunPod allocation, CPU contention, context, quantization and model size can affect performance. The ratios compare devices within LLMario2 using llama.cpp. They do not compare LLMario2 against a competing app.

## Evidence

[All 24 timing samples](Samples.csv) · [9B details](Linux-RTX-4090-9B.json) · [0.8B details](Linux-RTX-4090.json)

The JSON files reconstruct the measurement fields printed by the containers. Device names, CPU and driver came from the runtime logs. Values were rounded by the launcher before capture. Medians were recalculated from the logged samples and checked against the reported ratios.

[Benchmark harness](https://github.com/mannysinghx/LLMario/blob/626077a7e2ca495c1389c416a9bd83557ec276f5/LLMario2/benchmark_linux_gpu.py) · [9B launcher](https://github.com/mannysinghx/LLMario/blob/ac51b896791abf92bd5ae02d4d8cc5b2c3dd64eb/LLMario2/run_gpu_benchmark.sh) · [0.8B launcher](https://github.com/mannysinghx/LLMario/blob/598d9b8804d523a08cc89a4afd4a711cca95431d/LLMario2/run_gpu_benchmark.sh)

The launchers pin and verify the [9B Q4_K_M](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/tree/3885219b6810b007914f3a7950a8d1b469d598a5) and [0.8B Q4_0](https://huggingface.co/ggml-org/Qwen3.5-0.8B-GGUF/tree/8fea620810c4afa23dd6443f999a48574c1611a3) weights and [worker assets](https://github.com/ggml-org/llama.cpp/releases/tag/b13132).
