<p align="center">
  <img src="LLMario2/brand.png" alt="LLMario2 icon" width="112" height="112">
</p>

<h1 align="center">LLMario2</h1>

<p align="center">
  <b>Run open models on your own computer.</b><br>
  A private chat app for Apple silicon Macs and Windows, with its own inference engine.
</p>

## Download LLMario2 2.4.0 Beta 1

This is a prerelease. Both downloads include Python, LLMario2 Native and upstream llama.cpp. Windows detects NVIDIA, AMD and Intel Vulkan GPUs and falls back to CPU when needed. Customize themes and fonts in Appearance. Choose a download folder on any connected drive, save it as your default and optionally move existing models. Model weights download separately.

| Platform | Download | Install |
| --- | --- | --- |
| Mac with Apple silicon | [Mac disk image (.dmg)](https://github.com/mannysinghx/LLMario/releases/download/llmario2-v2.4.0-beta.1/LLMario2-2.4.0-beta.1-mac-arm64.dmg) | Open the disk image and drag **LLMario2 2.4.0 Beta 1** into Applications. |
| Windows x64 with AVX2 | [Windows Native (.zip)](https://github.com/mannysinghx/LLMario/releases/download/llmario2-v2.4.0-beta.1/LLMario2-2.4.0-beta.1-Windows-x64-Native.zip) | Extract the entire ZIP into a new folder. Open **LLMario2 2.4.0 Beta 1.exe** and keep the `_internal` folder beside it. |

1. Open **Discover** and search by task, model name or publisher.
2. Review the file size and estimated memory use. Choose a folder and confirm the download.
3. In **My models**, select **Load & chat**. You can also open a GGUF file you already have.

Chat starts in **Local** mode. **Auto** and **Web Search** can send queries to a search provider and return answers with citations. Optional image tools start off. Local vision, image generation and editing require Apple silicon and [additional setup](LLMario2/QUICKSTART.md#optional-image-tools).

[Release notes and checksums](https://github.com/mannysinghx/LLMario/releases/tag/llmario2-v2.4.0-beta.1) · [Beta setup and engine details](LLMario2/README.md) · [Website](https://llmario.com/#beta)

## LLMario2 Native and upstream llama.cpp

On an M4 Max with 64 GB, Native generated **424.37 tokens/s** on Qwen2.5 0.5B Metal versus **398.47** for upstream llama.cpp. Kimi Linear 48B-A3B CPU reply times were nearly tied at 416 ms and 418 ms. These are medians from ten warm requests per engine and model, measured before 2.4.0 added drafting. [See the engine comparison and trial data](LLMario2/README.md#engine-performance).

## MacBook Pro benchmark

LLMario2 completed a Qwen3.5 9B document lookup test **about 2× as fast as Ollama** on a MacBook Pro with an M4 Max chip. Each timed session included startup and three order lookups.

| Engine | Average session time | Correct answers |
| --- | ---: | ---: |
| **LLMario2** | **1.88 s** | 9/9 |
| llama.cpp | 3.27 s | 9/9 |
| Ollama | 3.68 s | 9/9 |

<details>
<summary>Test method and individual times</summary>

We used the same GGUF file and a 4,096-token context, rotating the launch order across three rounds. Times are in seconds. Lower is better.

| Round | LLMario2 | llama.cpp | Ollama |
| --- | ---: | ---: | ---: |
| 1 | 1.770 | 3.024 | 3.504 |
| 2 | 1.951 | 3.372 | 3.780 |
| 3 | 1.925 | 3.416 | 3.749 |

The comparison measures total session time for this task. Results vary by workload and hardware. In a separate Qwen4 chat test on the same Mac, all three engines generated about 77 tokens per second.

</details>

## Development

The app is in [LLMario2](LLMario2/README.md) and the website is in [website](website/README.md). See [CONTRIBUTING](CONTRIBUTING.md) to run the tests.

The original LLMario app, its Rust runtime and the Vortex research engine were removed from this branch on December 21, 2026. Their source remains in the Git history.

## License and credits

LLMario2 is licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) and the [third-party licenses](LLMario2/docs/LICENSES.md). It builds on [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT). Models are published by their authors under their own licenses. LLMario2 never redistributes model weights.
