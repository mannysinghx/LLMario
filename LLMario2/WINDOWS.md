# LLMario2 2.5.0 Beta 1 native Windows x64

Extract the entire ZIP into a new folder. Open **LLMario2 2.5.0 Beta 1.exe** beside the _internal folder. No separate Python or model server installation is needed. Choose Discover to download a GGUF or open a trusted model under My models. The Native ZIP includes the LLMario2 x64 CPU worker built from patched llama.cpp sources. It requires an AVX2-capable processor. Choose LLMario2 Native or upstream llama.cpp as your CPU engine in Settings. A configured LLMARIO_LOCAL_WORKER explicitly selects another worker. Extract into a new folder to avoid mixing previous builds. Local vision and image generation require the Mac build. The app saves preferences under %LOCALAPPDATA%/LLMario2/Beta 1. The executable is unsigned.

## GPU acceleration

Leave **Settings → Device** on **Automatic**. The app probes the bundled llama.cpp Vulkan worker at model load and picks the GPU with the most free memory (minimum 512 MiB). NVIDIA, AMD and Intel GPUs need a working Vulkan driver. Update your graphics driver if **Engine → Check setup** shows no compatible devices. No separate SDK or CUDA installation is required.

Choose a specific adapter or **CPU** to override Automatic. The session shows the GPU name and number of layers actually offloaded. Large models can split across GPU and CPU, and still need system RAM. If the selected card disappears, the worker fails to start or no layers fit, the app loads the model on the selected CPU engine before chat. CPU (memory mapped) bypasses Vulkan. A custom external worker uses its own device support.

Qt and PySide6 are dynamically linked under LGPLv3. See [Qt licensing](https://www.qt.io/licensing/open-source-lgpl-obligations) and [Qt source archives](https://download.qt.io/archive/qt/6.9/6.9.3/). You can replace the shared libraries in _internal with compatible builds.

The instructions below apply only to the Python portable archive.

# Windows preview

Use a writable, private folder and 64-bit Python 3.11 or later with Tk. If you already use a compatible llama-server, set LLMARIO_LOCAL_WORKER to its absolute path before starting LLMario.cmd. This overrides the CPU helper.

## Optional CPU setup

Download the matching original ZIP from [llama.cpp release b13378](https://github.com/ggml-org/llama.cpp/releases/tag/b13378) into the extracted LLMario directory. Leave it zipped. In that folder run the command for your Windows architecture.

~~~powershell
# Intel or AMD 64-bit
python -B windows_setup.py llama-b13378-bin-win-cpu-x64.zip
# ARM64 with native Python
python -B windows_setup.py llama-b13378-bin-win-cpu-arm64.zip
~~~

The helper checks the pinned SHA-256, executable architecture and expected option strings before creating windows-cpu. It does not change PATH, download files or install drivers. It refuses to overwrite an existing folder. Open LLMario.cmd and choose a trusted GGUF with a chat template. The CLI finds this worker automatically. Check it with `python -B desktop.py --doctor`.

~~~powershell
$env:LLMARIO_LOCAL_WORKER = (Resolve-Path .\windows-cpu\llama-server.exe).Path
python -B desktop.py C:\Models\chat.gguf --ask "What is a prime number?"
~~~

To uninstall, close the window and remove the extracted folder. Keep the model elsewhere. This setup has passed static checks on both original archives. Windows runtime dependencies, graphics acceleration and inference still require tests on physical Windows hosts.
