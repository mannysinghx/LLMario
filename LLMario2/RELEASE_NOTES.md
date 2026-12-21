# LLMario2 2.3.0 Beta 1

Windows and Mac now share one Studio release. Both include LLMario2 Native and upstream llama.cpp. Windows now includes Vulkan GPU acceleration. Apple silicon supports Metal and optional local image tools.

## What's new

- Windows Studio detects compatible NVIDIA, AMD and Intel GPUs and chooses the one with the most free memory. The bundled llama.cpp Vulkan worker fits model layers to available graphics memory. Choose an adapter or force CPU in Settings.
- See the active GPU and offloaded layer count in the session. If GPU startup fails or no layers fit, Studio retries with your selected CPU engine. Keep your Vulkan graphics driver up to date.
- Tested on a Windows CPU runner with simulated adapter loss. Physical GPU performance and compatibility remain unverified.

## Also included

- Choose Alpine, Ember, Dusk, Midnight or Follow System in **Appearance**. Pair your theme with Classic, System, Serif or Mono.
- Choose a one-time download location or save a new default. Change it later in **Settings**. Review model names, sizes and skipped files before moving eligible GGUF models. Existing files are never overwritten.
- See separate RAM and disk readings. **Load via disk** lets compatible Kimi Linear and Qwen4 models use memory-mapped CPU inference. It still requires RAM and may be slower.
- Choose between LLMario2 Native and upstream llama.cpp in Settings. The source tree also includes the Vortex Kimi CPU work from PR #24.

## Downloads

- **Mac DMG** for Apple silicon. Drag the app into Applications. The standalone app keeps the Beta 1 settings directory for compatibility.
- **Windows Native ZIP** for x64 CPUs with AVX2. Extract the entire ZIP into a new folder. Open **LLMario2 2.3.0 Beta 1.exe** next to the _internal folder. The executable is unsigned.
- **Mac ZIP** for a writable folder with the bundled CLI. Keep the launcher beside the app. Preferences stay in the adjacent LLMario Data folder.
- **Portable ZIP** for Python 3.11 or later. Includes Apple silicon and Linux ARM64 workers. For Studio on Windows use the Native ZIP.
- **SHA256SUMS** covers all four packages.

The Mac app is ad hoc signed and has no Apple notarization. Model weights are separate downloads.
