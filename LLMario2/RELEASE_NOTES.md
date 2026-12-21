# LLMario2 2.1.0 Beta 1

This prerelease adds appearance controls, model library management and more options for running large local models on Apple silicon.

## What's new

- Choose Alpine, Ember, Dusk, Midnight or Follow System in **Appearance**. Pair your theme with Classic, System, Serif or Mono.
- Choose a one-time download location or save a new default. Change it later in **Settings**. Review model names, sizes and skipped files before moving eligible GGUF models. Existing files are never overwritten.
- See separate RAM and disk readings. **Load via disk** lets compatible Kimi Linear and Qwen4 models use memory-mapped CPU inference. It still requires RAM and may be slower.
- Choose between LLMario2 Native and upstream llama.cpp in Settings. The source tree also includes the Vortex Kimi CPU work from PR #24.

## Downloads

- **Mac DMG** for Apple silicon. Drag the app into Applications. The standalone app keeps the Beta 1 settings directory for compatibility.
- **Mac ZIP** for a writable folder with the bundled CLI. Keep the launcher beside the app. Preferences stay in the adjacent LLMario Data folder.
- **Portable ZIP** for Python 3.11 or later. Includes Apple silicon and Linux ARM64 workers. The new Studio interface requires macOS.
- **SHA256SUMS** covers all three packages.

The Mac app is ad hoc signed and has no Apple notarization. Model weights are separate downloads. The [Windows standalone build](https://github.com/mannysinghx/LLMario/releases/tag/llmario2-beta-1) remains at Beta 1.
