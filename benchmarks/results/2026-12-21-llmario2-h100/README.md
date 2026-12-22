# LLMario2 • H100 worker benchmarks

Linux x86_64 · 2.3.0 Beta 1 · llama.cpp b13132 CUDA 12.8 · driver 595.112.07

| Model | GPU layers | GPU tok/s | CPU tok/s | Ratio | GPU sec | CPU sec |
|---|---:|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B | 42 | 156.38 | 18.31 | 8.54× | 0.959 | 8.060 |
| GLM-4.5-Air | 48 | 113.00 | 6.61 | 17.08× | 1.268 | 21.311 |
| DeepSeek-R1-Distill-Llama-70B | 81 | 30.07 | 1.56 | 19.25× | 4.376 | 84.193 |
| Kimi-K2-Instruct | 62 | 61.06 | — | — | 2.323 | — |

## Reading the table

GPU and CPU times cover the full local HTTP request after startup. Throughput uses 128 tokens divided by the worker's predicted time. Each figure is the median of three writing requests. Ratios use unrounded median throughputs. [All request and startup times](Samples.csv) include the 17.48 s first Qwen 4 request, the 32.27 s second GLM request and the 48.99 s second DeepSeek request on GPU. These are small samples with significant latency variation.

LLMario2 started each worker via desktop.session, first with automatic placement, then forced CPU. The launcher checked offloaded layers and rejected fallback. It sent non-streaming chat requests directly to the local worker with temperature zero, a 4,096-token context, prompt caching disabled, one 8-token warmup and three 128-token outputs. Counts include any reasoning tokens. No answer quality or visible-text latency was measured. These Linux results do not establish Windows Vulkan performance. The earlier RTX 4090 streaming benchmark used different timing and sampling methods.

## Hardware and weights

The single H100 NVL host used a Xeon Platinum 8452Y and 12 inference threads for Qwen 4, GLM and DeepSeek. Kimi K2 ran separately on a Xeon Platinum 8470 host with three H100 SXM 80 GB GPUs. The worker logged 62 layers offloaded. Device memory in use after startup was 76,433, 79,861 and 78,595 MiB. Its CPU-only worker failed to start, so there is no Kimi speedup estimate. UD-TQ1_0 is a heavily compressed quantization. Treat this as a throughput test only.

- [Qwen4-35B-A3B](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad) · UD-Q4_K_M · 35.18 GB
- [GLM-4.5-Air](https://huggingface.co/unsloth/GLM-4.5-Air-GGUF/tree/506d64aa8c5cfe9dbbf00bc7a15739438f83204d) · Q4_K_M · 72.98 GB
- [DeepSeek-R1-Distill-Llama-70B](https://huggingface.co/unsloth/DeepSeek-R1-Distill-Llama-70B-GGUF/tree/732dd974083ea5877d7b6d788b36fe7c2e5eab36) · Q4_K_M · 42.52 GB
- [Kimi-K2-Instruct](https://huggingface.co/unsloth/Kimi-K2-Instruct-GGUF/tree/23bf90d8196ddfcb3328a6f60c99a9bdb5c1dadf) · UD-TQ1_0 · 243.60 GB

[Reproduction script](https://github.com/mannysinghx/LLMario/blob/85409b483c9adf4855717d20af1dc101bc942c63/LLMario2/run_family_benchmark.sh) with pinned source and SHA-256 checks. Run on disposable Ubuntu 24.04 hosts with Python 3.11+ using `bash run_family_benchmark.sh nvidia qwen4 glm r1` and `bash run_family_benchmark.sh nvidia k2`.
