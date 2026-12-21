# LLMario2 Windows hardware benchmark

Extract the whole benchmark ZIP to a writable folder on Windows x64 with AVX2. Connect AC power, close other heavy workloads and run **Benchmark.cmd**. No administrator access or Python installation is needed. The benchmark is unsigned.

Each invocation downloads the published LLMario2 2.3.0 Beta 1 Windows ZIP and Qwen3.5 0.8B Q4_0 from Hugging Face (about 840 MB combined). It verifies both SHA-256 hashes and removes the temporary files after the test. Allow 2 GB of free space. No model weights are included.

The script uses the release's desktop session and streaming code with its original binaries. It tests Native CPU, upstream llama.cpp CPU and each supported NVIDIA, AMD or Intel Vulkan adapter. Each configuration gets two fresh launches, one arithmetic check per launch and six measured replies. The second pass reverses both device order and prompt order. Each reply starts a new conversation with prompt reuse off, a 4,096-token context and a 128-token output limit. GPU runs must report offloaded layers and the requested device. CPU fallback and incomplete runs are excluded from comparisons.

**windows-benchmark.json** contains the hardware and driver names, prompts, answer hashes, errors, timings and medians. Results stay local. A later run in the same folder replaces this file. Save each machine's results separately.

- **first_ms** measures the streaming request to the first visible text, excluding startup.
- **total_ms** covers the full streaming request.
- **decode_tps** estimates generation speed from the remaining 127 tokens after first text.
- **decode_vs_native** and **decode_vs_llamacpp** divide median GPU throughput by the respective CPU throughput on this machine. Values above 1 favor GPU.
- **latency_speedup_vs_…** divides median CPU completion time by GPU completion time.

A CPU-only result cannot establish GPU speedup. Results for this small model and short prompts do not predict performance for large models or longer contexts.
