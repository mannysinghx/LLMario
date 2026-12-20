# LLMario2 Beta 1

[Download the prerelease](https://github.com/mannysinghx/LLMario/releases/tag/llmario2-beta-1) · [Quick start](QUICKSTART.md) · [Original LLMario](../README.md)

LLMario2 is a separate desktop build with a local inference engine, model discovery, GGUF downloads, chat, optional web research and optional image tools. The original LLMario app and release line remain available.

## Apple silicon Mac

1. Download **LLMario2-Beta-1-mac-arm64.zip** and **SHA256SUMS**. Compare the output of `shasum -a 256 LLMario2-Beta-1-mac-arm64.zip` with the corresponding line.
2. Extract to a new, writable folder. Keep the app, CLI and setup scripts together. The app is ad hoc signed and has no Apple notarization. macOS may block launch.
3. Open **LLMario2 Beta 1.app**. Select a model in **Discover**, review the size and choose a download folder. Use **Load & chat** to start. Model weights are separate downloads under their publishers’ terms.

Chat starts in Local mode. Web requests send queries to external services. Image tools start off and require separate setup. Existing LLMario2 installations may share model storage preferences and optional image dependencies. Keep the beta in its own folder to isolate its adjacent data directory.

## Portable package and development

The portable ZIP includes Python sources and prebuilt workers for Apple silicon and Linux ARM64. It requires Python 3.11 or later. The redesigned desktop UI targets Apple silicon. Windows requires a separate worker and has not been verified for this beta.

This directory contains the app source, selected regression tests and native patches. The original Rust workspace builds separately. For a packaging build, verify and extract the portable release and copy its `bin/` and `linux/` directories here. These prebuilt binaries are distributed as release assets. The [native notes](native/README.md) describe engine development.

On Apple silicon with Python 3.13, run the following from this directory.

```sh
mkdir -p tmp dist home
python3.13 -m pip install --target tmp/vendor PyInstaller==6.22.3
python3.13 -m pip install --target tmp/webkit-vendor -r requirements-mac-ui.txt
python3.13 -B -m unittest discover
bash build-app.sh
python3.13 -B package.py
```

See [NOTICE](NOTICE) and [licenses](docs/LICENSES.md) for third-party components.
