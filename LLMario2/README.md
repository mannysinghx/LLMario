# LLMario2 2.5.0 Beta 1

[Download the prerelease](https://github.com/mannysinghx/LLMario/releases/tag/llmario2-v2.5.0-beta.1) · [Quick start](QUICKSTART.md)

LLMario2 is a desktop app with a local inference engine, model discovery, GGUF downloads, chat, optional web research and optional image tools. Both standalone apps offer LLMario2 Native (default) and upstream llama.cpp in Settings. See [engine setup](QUICKSTART.md#choose-the-inference-engine) for build requirements.

## Engine performance

On an Apple M4 Max with 64 GB, **LLMario2 Native** generated **6.5% more tokens per second** than upstream llama.cpp on Qwen2.5 Metal. The two engines finished the Kimi CPU request about 2 ms apart.

| Model and device | Engine | First text | Full reply | Visible tokens/s |
|---|---|---:|---:|---:|
| Qwen2.5 0.5B Q4_K_M · Metal | LLMario2 Native | 14.5 ms | 217.2 ms | **424.37** |
| | llama.cpp | 15.0 ms | 230.9 ms | 398.47 |
| Kimi Linear 48B-A3B Q4_K_M · CPU | LLMario2 Native | 205.6 ms | 416.2 ms | **72.75** |
| | llama.cpp | 207.9 ms | 418.5 ms | 71.83 |

Medians from ten warm requests per engine and model on December 21, 2026, measured before 2.4.0 added drafting. Each pair used the same GGUF and prompt with zero cached prompt tokens. All 40 replies matched the expected output. The updated Mac package also passed all 16 exact-digit checks. These short tests exclude startup.

[Prompts and methodology](../benchmarks/results/2026-12-21-apple-m4-max-64gb-llmario2/SUMMARY.md) · [Machine-readable metrics](../benchmarks/results/2026-12-21-apple-m4-max-64gb-llmario2/metrics.json)

## New in 2.5.0 Beta 1

The app in the Mac ZIP now opens when you start it straight from a download. On Mac, LLMario2 Native frees its saved chats when it releases an idle model and no longer cuts off the end of a reply near the context limit. When a model shows no room while another is loaded, **Unload & check** in **My models** frees the memory and checks again.

## Faster chat since 2.4.0

**Auto** chat is faster in three ways. Studio can keep recent chats in memory so switching back does not reread them. On Macs with memory to spare, an idle model stays ready for an hour instead of five minutes. LLMario2 Native on Metal drafts ahead when a reply repeats earlier text, such as an edited file. See [Returning to a chat](QUICKSTART.md#returning-to-a-chat) for the limits and memory use.

## Studio features

- Windows Studio automatically detects compatible NVIDIA, AMD and Intel GPUs with the bundled llama.cpp Vulkan worker. Choose a device or CPU engine in **Settings**. If GPU loading fails, Studio falls back to CPU. See [Windows setup](WINDOWS.md#gpu-acceleration).
- Choose a landscape theme and interface font in **Appearance**.
- Set a default model folder in **Settings** or at download time. Review eligible files before moving them. Open files and destination conflicts stay in place.
- Check available RAM and free disk space separately. **Load via disk** offers memory-mapped CPU inference for compatible Kimi Linear and Qwen4 models.
- Choose LLMario2 Native or upstream llama.cpp on Apple silicon and Windows x64.

## Standalone downloads

| Platform | Download | SHA-256 |
| --- | --- | --- |
| Apple silicon Mac | [Mac DMG](https://github.com/mannysinghx/LLMario/releases/download/llmario2-v2.5.0-beta.1/LLMario2-2.5.0-beta.1-mac-arm64.dmg) | [Mac checksums](https://github.com/mannysinghx/LLMario/releases/download/llmario2-v2.5.0-beta.1/SHA256SUMS) |
| Windows x64 with AVX2 | [Windows Native ZIP](https://github.com/mannysinghx/LLMario/releases/download/llmario2-v2.5.0-beta.1/LLMario2-2.5.0-beta.1-Windows-x64-Native.zip) | [Native ZIP checksum](https://github.com/mannysinghx/LLMario/releases/download/llmario2-v2.5.0-beta.1/SHA256SUMS) |

**Mac.** Open the DMG, drag LLMario2 2.5.0 Beta 1 into Applications and eject the disk image. The app uses Metal and saves preferences in `~/Library/Application Support/LLMario2/Beta 1`. It is signed with an Apple Developer ID and notarized by Apple. macOS may ask you to confirm the first time you open a downloaded copy.

**Windows.** Extract all files into a new folder. Launch **LLMario2 2.5.0 Beta 1.exe** beside the `_internal` folder. The app is unsigned. Windows may show a publisher warning. Preferences are stored in `%LOCALAPPDATA%/LLMario2/Beta 1`.

Both standalone apps include Python and the LLMario2 engine, which builds on llama.cpp. The **Native** ZIP adds the optimized x64 CPU worker, native GGUF header reader, adaptive threading and guarded token selection. The earlier Windows ZIP used a stock worker. When a model is loaded, look for **LLMario2 Native** or **llama.cpp** in the session label. A custom `LLMARIO_LOCAL_WORKER` overrides the bundled worker.

The [Windows workflow](../.github/workflows/llmario2-standalone.yml) tests the extracted Studio app with a verified Qwen3.5 0.8B download, a custom default folder and two chat turns per engine.

## First chat

In **Discover**, select a model, check the size and choose a folder. Open **My models** and click **Load & chat**. Model weights are separate downloads subject to the publisher’s terms.

Local chat runs on your computer. Web tools can send queries to external services. Image tools start off. Local vision, generation and editing require Apple silicon. For optional setup, copy **Optional tools** from the DMG into a writable folder and follow the [quick start](QUICKSTART.md#optional-image-tools).

## Portable package and development

The [Python portable ZIP](https://github.com/mannysinghx/LLMario/releases/download/llmario2-v2.5.0-beta.1/LLMario2-2.5.0-beta.1-portable.zip) requires Python 3.11 or later and includes Apple silicon and Linux ARM64 workers. It requires a separate worker on Windows.

For the exact standalone build sources, see the [shared release tag](https://github.com/mannysinghx/LLMario/tree/llmario2-v2.5.0-beta.1/LLMario2). The Mac DMG and ZIP were rebuilt from a later commit to sign them. The app's own code is the same. The instructions below build ZIP packages from this checkout.

This directory contains the app source, selected regression tests and native patches. The original Rust workspace builds separately. For a packaging build, verify and extract the portable release and copy its `bin/` and `linux/` directories here. These prebuilt binaries are distributed as release assets. The [native notes](native/README.md) describe engine development.

On Apple silicon with Python 3.13, run the following from this directory.

```sh
mkdir -p tmp dist home
python3.13 -m pip install --target tmp/vendor PyInstaller==6.22.3
python3.13 -m pip install --target tmp/webkit-vendor -r requirements-mac-ui.txt
python3.13 -B -m unittest discover
LLMARIO_STOCK_SERVER=/absolute/path/to/llama-server bash build-app.sh --dmg
python3.13 -B package.py
```

Both build scripts stop if an engine file contains your home folder path, which compilers store for crash messages. Clean the file with `python3.13 -B scrub_paths.py --fix bin/gateway`. This keeps its code unchanged and signs it again.

See [NOTICE](NOTICE) and [licenses](docs/LICENSES.md) for third-party components.
