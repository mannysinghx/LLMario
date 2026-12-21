# Windows preview

Native Windows inference has not been validated. Use a writable, private folder and 64-bit Python 3.11 or later with Tk. If you already use a compatible llama-server, set LLMARIO_LOCAL_WORKER to its absolute path before starting LLMario.cmd. This overrides the CPU helper.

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
