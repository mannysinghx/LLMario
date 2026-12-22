# LLMario2 2.4.0 Beta 1

Auto chat returns to earlier conversations faster and speeds up replies that repeat earlier text. Windows and Mac share one Studio release with LLMario2 Native and upstream llama.cpp.

## What's new

- **Switch chats without the wait.** Auto can keep recent chats in the worker's memory, so returning to one does not reread it. On an M4 Max with 64 GB and Qwen3.5 9B, going back to a 2,131-token chat took 0.10 seconds instead of about 3. The cache uses only part of the spare memory and is off when room is tight, on battery and for Windows GPU sessions.
- **A longer ready window.** On Metal with memory to spare, an idle model stays loaded for an hour instead of five minutes.
- **Faster edits.** LLMario2 Native on Metal guesses a few tokens ahead when a reply repeats earlier text, and the model checks every guess. The same 9B model rewrote a code file at about 109 tokens per second instead of 72, with identical text. Ordinary writing was unchanged on that model and about 4% slower on a 0.8B model.
- **Memory.** In that test the worker used about 1.3 GB instead of 0.73 GB, excluding the model file. Unload the model to release it.
- These speeds were measured on one Mac. On Windows the packaged test confirms that returning to a chat reuses the cache, but the time saved was not measured there.

## Windows GPU support

- Windows Studio detects compatible NVIDIA, AMD and Intel GPUs and chooses the one with the most free memory. The bundled llama.cpp Vulkan worker fits model layers to available graphics memory. Choose an adapter or force CPU in Settings.
- See the active GPU and offloaded layer count in the session. If GPU startup fails or no layers fit, Studio retries with your selected CPU engine. Keep your Vulkan graphics driver up to date.
- Tested on a Windows CPU runner with simulated adapter loss. Physical GPU performance and compatibility remain unverified.

## Also included

- Choose Alpine, Ember, Dusk, Midnight or Follow System in **Appearance**. Pair your theme with Classic, System, Serif or Mono.
- Choose a one-time download location or save a new default. Change it later in **Settings**. Review model names, sizes and skipped files before moving eligible GGUF models. Existing files are never overwritten.
- See separate RAM and disk readings. **Load via disk** lets compatible Kimi Linear and Qwen4 models use memory-mapped CPU inference. It still requires RAM and may be slower.
- Choose between LLMario2 Native and upstream llama.cpp in Settings.

## Downloads

- **Mac DMG** for Apple silicon. Drag the app into Applications. The standalone app keeps the Beta 1 settings directory for compatibility.
- **Windows Native ZIP** for x64 CPUs with AVX2. Extract the entire ZIP into a new folder. Open **LLMario2 2.4.0 Beta 1.exe** next to the _internal folder. The executable is unsigned.
- **Mac ZIP** for the command line. Extract it into a writable folder and run `./llmario`. Keep the launcher beside the app. Preferences stay in the adjacent LLMario Data folder. If you open the ZIP's app from Finder after downloading it, macOS may run it from a read-only copy and it will close. Use the DMG for the desktop app.
- **Portable ZIP** for Python 3.11 or later. Includes Apple silicon and Linux ARM64 workers. For Studio on Windows use the Native ZIP.
- **SHA256SUMS** covers all four packages.

The app in the Mac DMG and ZIP is signed with an Apple Developer ID and notarized by Apple. The first Mac files for this version were not, so macOS blocked them. If you see that warning, download the DMG again. The app's own code did not change. The Mac programs in the portable ZIP are ad hoc signed. Model weights are separate downloads.
