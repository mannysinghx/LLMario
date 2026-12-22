# LLMario2 2.5.0 Beta 1

Use a trusted local GGUF chat model with an embedded template. No model weights are bundled. This experimental package is for one user on a private device.

## Studio for Mac and Windows

Open the DMG on Apple silicon and drag the app into Applications. On Windows x64 with AVX2, extract the entire Native ZIP and run **LLMario2 2.5.0 Beta 1.exe**. Both standalone apps include their engines. See [Windows setup](WINDOWS.md) for details.

1. Open **Discover** to search the included GGUF catalog by task, name or publisher. The size shown is for one suggested version. **Likely fits** is a preliminary estimate. Choose **Hugging Face** for live public repository search.
2. Click **Download** to fetch the list of versions and a sample of the model header. Review the file size, available memory and checksum information. Review the full path under **Use default folder** or select **Choose another folder…** for a one-time location. Check **Use this folder by default for future downloads** to remember it after a successful transfer. You can also use **Settings → Default model download folder → Change folder…** and **Save settings**. After changing the default, review the list and choose **Move models** or **Keep in place**. You can revisit **Settings → Move models from previous folder…** to retry skipped files. The move covers detected GGUF chat models in the previous folder, including their shards. Open models, conflicts and image-tool assets stay in place. The app checks the GGUF and any published SHA-256 before offering **Load & chat**.
3. Use **My models** to reopen a download, open a local file or scan a folder. **Direct download** accepts trusted HTTPS links. Use **Engine** for diagnostics and **Settings** for device, performance, context length and thinking. Changing engines or devices reloads the current model.
4. Press Return to send and Shift+Return for a new line. **Attach** adds a text document up to 128 KiB. **Monitor** shows the model, session route and reply measurements. **Unload** releases the worker. Chats and attachments stay in memory until you quit.

### Windows GPU acceleration

In the Windows Native ZIP, leave **Device** on **Automatic** for NVIDIA, AMD and Intel Vulkan GPUs. Open **Engine** to check detected devices. The session shows the GPU and layer count after loading. Choose a specific adapter or force CPU in Settings. Both CPU engines share the bundled llama.cpp Vulkan worker and recover to CPU on GPU startup failure. See [Windows setup](WINDOWS.md#gpu-acceleration).

### Choose the inference engine

In **Settings → Inference engine** (**CPU engine** on Windows), select **LLMario2 Native** (default, the
optimized llama.cpp fork) or **llama.cpp** (upstream). Studio remembers the choice
and reloads the current model when you switch. Both run locally. Existing
installations start on Native when upgrading from the previous picker.

For **Kimi Linear 48B-A3B Instruct** on a memory-limited Mac, try **Device → CPU
(memory mapped)** with 2,048 context tokens. Long prompts can touch more pages,
increase disk traffic and slow responses.

```sh
./llmario --backend native /path/to/qwen.gguf --ask "What is 17 plus 25?"
./llmario --backend llamacpp /path/to/qwen.gguf --ask "What is 17 plus 25?"
```

Both standalone packages include both workers. For a source build, set
`LLMARIO_STOCK_SERVER` to the absolute path of the upstream llama-server
executable (tested with build 13132, commit 756aea708) before running
`bash build-app.sh`. For portable builds, put the upstream `llama-server` beside the runtime or use `runtimes/windows-amd64/upstream/llama-server.exe` on Windows x64.
The existing `LLMARIO_LOCAL_WORKER` override applies to the Native slot only.

### Community model downloads

Choose **Discover → Abliterated** to search public Hugging Face GGUF repositories labeled “abliterated”. Enter a model family such as Qwen4 or leave the field empty to browse. Publishers use this label for models modified to reduce refusals. The name alone cannot verify behavior, quality or licensing. Review the publisher before downloading.

Choose **Download from a link** to paste a public Hugging Face repository, a GGUF file page, or a direct HTTPS file URL. Hugging Face links on main or a specific commit open version review. A link to one shard selects the entire set. Direct downloads and single files with a manual SHA-256 start when you click **Continue**. Check the folder first. Once verification completes, choose **Load & chat**.

When the publisher provides only Safetensors at the pasted link, you can check for a companion repository ending in `-GGUF`. A community edition that reuses the original filenames gets its own publisher and repository subfolder inside your chosen folder. This keeps both sets of weights and their settings separate.

### Advanced controls

Load a model, then choose **Advanced controls** above the message box. A dot marks an active custom profile. **Save changes** applies to the next request in every chat using that model file. **Restore defaults** clears this model’s profile. Start a new chat to leave earlier replies behind. Profiles are stored locally by file path in `model-controls.json`. Avoid putting secrets in instructions.

- **Chat & creativity** lets you enter system instructions for ordinary chat and web answers. **Model defaults** skips those instructions and uses the worker’s sampling and thinking defaults. You can override temperature and the reply token limit in either mode. Higher temperatures may slow generation. The context window still limits the reply. A reply that hits your limit is labeled and may be incomplete. These controls cannot change learned behavior or guarantee that the model will answer every request.
- **Web answers** controls SafeSearch, use of background knowledge and inline citation guidance. Source cards stay available. SearXNG and Brave receive the selected filtering level. Tavily requires Provider default. Search engines may apply other limits. Check the evidence even when citations look correct.
- **Image search** has a separate SafeSearch setting, initially Strict. **Vision** changes description guidance. **Image generation** can use the selected style, your exact request or a custom style. Exact skips prompt rewriting even in combined tasks. Use up to 2,000 characters for the exact request. Steps affect speed and a fixed seed helps repeat a result. These controls leave the image tool switches in Settings unchanged.

### Using the web in Mac chat

Load a model and choose a mode by the message box. Each new chat starts in **Local**. Use Local for private work. **Web Search** searches your current question or opens up to five public HTTPS links you paste. **Auto** uses rules and, when needed, the loaded model to decide whether to go online. It can send the current question without another prompt. Attachments and earlier turns stay local. Avoid private details and signed links.

The default provider is SearXNG on this Mac. Start Docker and run `bash setup-web.sh` from the extracted folder once with Python 3.13 available. The container listens on 127.0.0.1 port 18483 and forwards queries to external engines. Restart it with `docker start llmario2-searxng`. **Web settings** also supports Brave or Tavily with a key held until quit. Allow and block lists restrict result selection and page reads, including redirects. They do not control external engines or your browser.

When a search identifies a matching airport station or team, Auto and Web Search can also read NOAA aviation observations or ESPN schedules. Site restrictions still apply. Airport readings show the observation time in UTC. Completed games from ESPN schedules use Eastern time. Check the time on each source, since observations, closing prices and final scores can lag. The total time alongside a web answer includes retrieval and local generation.

Click numbered citations to inspect sources in your browser. Check the dates and verify claims, since pages may be misleading and search excerpts can be incomplete. The reader handles plain text and HTML without running page scripts. Stop cancels the answer, though a request already sent may finish. Web settings can disable caching or clear saved results. Questions flagged as time-sensitive bypass the cache. Up to 100 search and page records are reused for 15 minutes and may remain on disk after expiry.

### Optional image tools

Image tools start **off**. On an Apple silicon Mac, open Terminal in the extracted package and run `python3.13 setup-images.py` once. This optional installer verifies about 7 GB of model files, uses the configured model volume or ~/LLMario Models and installs a separate Python environment under ~/Library/Application Support/LLMario2. For online images also start the local SearXNG container as described above.

1. In **Settings**, select **Image tools** and choose online search, local vision or creation independently. Save, then load a chat model.
2. In **Auto**, try “Find photos of coastal lighthouses and compare them, then generate an original image of a lighthouse at sunset.” The gallery links to public sources. Check names, facts, image rights and transcribed text yourself. For research with text sources, include “research” in the question. Image search uses SearXNG even if another text search provider is selected. It sends a query and fetches public images, never your uploaded photos. Safe search cannot guarantee suitable results.
3. In **Local**, use **＋ Photo**, paste or drop up to three JPEG, PNG or WebP files. Choose **Describe / OCR** to read text, or select **Edit** to request a change. To remove the background, attach one photo, choose **Remove background** and send a message. Choose **Create** for a new picture. Set a style, shape and Fast or Detailed resolution. On a gallery card, **Describe** or **Edit** attaches the photo to your next message.
4. New PNGs are saved in **Studio/Creations**. Use **Show in Finder** to open the folder. Temporary copies of attachments and results are kept in a session folder until tools are switched off or the app exits normally. Turning tools off clears image previews. Saved files remain. For a fresh conversation without earlier descriptions, start a new chat.

Qwen3-VL 2B runs with the bundled runtime. FLUX.2 Klein 4B uses the optional mflux environment, and U²-Net runs locally for transparent cutouts. These workers exit after use. When memory is tight LLMario may unload and restore the chat model around a task. Use Fast quality or disable individual tools on slower machines. On unsupported computers, leave the master option off.

The Mac build uses the same session manager, chat loop and binaries as the classic window. Launch with `--classic` for Tk. To rebuild with the existing PyInstaller environment, install the UI bindings with `python3.13 -m pip install --target tmp/webkit-vendor -r requirements-mac-ui.txt` and run `bash build-app.sh`. Portable systems without these bindings keep the classic window.

An optional Mac preference at `~/Library/Application Support/LLMario2/storage.json` can restrict desktop and CLI model downloads to a mounted volume. Set `volume` to the absolute mount path and `folder` to the default directory on it. If the volume is disconnected, downloads stop until it is available. Existing files can still be opened from other disks.

### Z-Image Turbo on Apple silicon

With **Settings → Image tools → Create & edit** enabled, choose **Z-Image Turbo · Direct** in the image generator menu above the message box. Select **Create** to type an image description directly or use **Automatic** with a request such as “Draw a red canoe under a pine tree.” **Create** runs locally, uses your prompt without a chat rewrite, added style or app content filter, and saves a PNG in Studio/Creations. Use up to 2,000 characters. The model has its own text length and capability limits.

**Research & create** can access the web and normally uses a design brief based on the references. For the US luxury electric SUV example, Auto checks Mercedes-Benz and Cadillac catalogs. Z-Image Turbo uses the written brief. FLUX.2 Klein also receives the two cabin photos when editing is available. The response shows the input type, image generation time and full elapsed time including any model reload. Select **Exact** in Advanced controls to skip that rewrite. Image SafeSearch is independent. Use **Local → Create** for private requests. Edits still use FLUX.2 Klein. Change Z-Image steps and seed in Advanced controls. Nine steps is the default. With limited available memory, the app may temporarily unload your chat model.

To install this optional generator on another compatible Mac, close large models and run `python3.13 setup-images.py --z-image` in the extracted package. Allow about 50 GB of free space for the verified [Tongyi-MAI checkpoint](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) and a locally converted 8-bit MLX copy. Start the app again after installation. Standard image setup remains separate and image tools are off on a fresh install.

## Classic chat window

Pick a model from the top menu or open **Models** for your downloads and saved folders. Use the filter to find a filename or model name and **Fits this context** to hide entries that need a smaller context. The quick menu includes loadable local files found at startup. **Hugging Face…** opens the online browser. No network search runs at launch.

Press Return to send and Shift+Return to add a line. **Stop** interrupts the response. **Copy reply** copies the most recent response. **New chat** keeps earlier conversations in the sidebar until you quit. Select one to return to it, including after unloading or changing models. **Remove chat** forgets the selected chat without touching the model file. A copy can stay in the open model's memory until you choose **Unload**. See Returning to a chat. Conversation text and attachments are held in memory only.

Choose **Settings** for performance, device, context length, thinking and diagnostics. **Monitor** shows the active settings, elapsed generation time and the latest response measurements. **Unload** releases the active worker. On Mac use ⌘N for a new chat, ⌘O for a file, ⌘, for settings, and ⌘⇧M for Monitor. Use Ctrl instead of ⌘ on other platforms.

## Search Hugging Face

Choose **Hugging Face…** to fetch up to 40 popular public GGUF repositories live. Click a row to compare files, enter a name and choose **Search**, or return to the current list with **Popular**. Select a repository, or type an exact owner/name and choose **View files**. Check the publisher and license. Private and gated repositories are unsupported.

Each row shows the quantization inferred from the filename, total download size, estimated free memory, number of files and filename. Choose a row and destination, then click **Download selected**. Multi-part models download as a set. Open the selected result after verification. The **Direct download** tab still accepts a URL.

Search sends the query to Hugging Face. Viewing files requests a repository listing and reads up to 64 KiB of one GGUF header. No prompts, local model inventory or personal files are sent. The memory estimate uses that model geometry for the variants, the selected context capped to the model limit, runtime overhead and the launcher's memory reserve. A ≥ sign means the cache requirement is unknown and excluded. Mixed architectures in one repository, GPU limits and actual memory availability may change fit. The app rechecks the downloaded model locally. Downloads use the listed revision and check file sizes and available SHA-256 hashes. An existing single-file model with the correct size and published SHA-256 is verified and reused. A conflicting file is never replaced. Use **Models → My models** to reopen downloaded weights offline.

## Terminal

Open Terminal in the extracted Mac folder alongside LLMario2 2.5.0 Beta 1.app and keep the llmario launcher beside it. In the portable folder use `python3 -B launch.py` instead of `./llmario`. On Windows use `python -B launch.py`. To load a local file, ask a question or start an interactive session, run any of the following.

~~~sh
./llmario --discover "/path/to/models"
./llmario "/path/to/model.gguf" --ask "What causes the tides?"
./llmario "/path/to/model.gguf" --chat
./llmario --ask "Reply with the capital of Japan."
~~~

Omitting the path reuses the last selected model. Interactive chat keeps history until `/new` or `/quit`. Repeat `--ask` for independent queries on a single worker or use `--batch` to read a JSON string per line from standard input.

~~~sh
./llmario --hf-search "Qwen3.5-9B"
./llmario --hf-files unsloth/Qwen3.5-9B-GGUF --context 8192
./llmario --hf-download unsloth/Qwen3.5-9B-GGUF --quant Q4_K_M --ask "Explain the tides."
~~~

The last command downloads the selected weights and queries them locally. For download only, omit `--ask` and its prompt. Standard output will contain the saved path. Use `--models-dir "/path/to/models"` for a different destination. If a quantization occurs more than once, replace `--quant Q4_K_M` with `--hf-file` and the exact path from the listing. For split sets use the first part. Search and file commands print JSON, with sizes in bytes. The `minimum_only` flag marks incomplete estimates.

## Offline updates and rollback

For managed portable installations, extract each trusted archive separately and verify its checksum. Close the app and run these commands from the extracted LLMario directory. Use a new empty store on first use. The installer checks the payload, keeps each build in its own folder and switches the active record only after verification. No network call is required.

~~~sh
python3 -B install.py --update "$HOME/LLMario-store"
app=$(python3 -B install.py --active "$HOME/LLMario-store")
"$app/LLMario.command" --doctor
~~~

To update, run the same commands from a newer verified archive. To return to the previous copy run `python3 -B install.py --rollback "$HOME/LLMario-store"` and read the active path again. On Windows use `python` instead of `python3` and open LLMario.cmd in the printed folder. If the active files are damaged, run rollback from an intact extracted installer. The active record stores two manifest hashes. Each version retains its own state. Keep GGUF files elsewhere and select the model again after switching versions. Updates do not remove old copies. A plain installation created with --to stays separate from this store.

## Constrained short answers

For plain ChatML models such as SmolLM2, `--plain-chatml` omits implicit template instructions and renders only supplied messages. This may change responses and omits any model-specific template features. Use it only with simple text prompts and a bundled worker on Auto. The default retains the embedded template.

When copying identifiers from the current prompt, use `--answer-format extract-digits`. This limits the bundled worker to contiguous ASCII digit sequences of 1 to 32 digits in that prompt, including leading zeros. Add `--digits-width 4` to consider only sequences of four digits. With one candidate the answer is forced. With multiple candidates the model can still select the wrong one. Up to 64 distinct eligible sequences are allowed. Use ordinary digits for arithmetic.

For free-form writing, `--avoid-repetition` applies the bundled worker's DRY penalty to repeated sequences in the last 512 tokens. This can change wording and harm intentional repetition. Use it without constrained answers or model defaults.

For fixed-length numeric records, combine `--answer-format digits --digits-width 4` with `--ask` or `--batch`. Choose 1 through 32 digits. The grammar constrains generation to that width. It cannot guarantee the correct identifier.

For a bundled worker, add `--answer-format word` or `--answer-format digits` to --ask or --batch with automatic thinking. The grammar accepts one to 64 ASCII letters or one to 32 digits, respectively. A tokenizer may attach up to two leading spaces, tabs or newlines to the first token. These are removed before returning the validated value. Leading zeros remain intact. For numeric replies, the original prompt goes directly to the chat template. The client validates the completed answer before emitting it. This limits the shape of a reply and cannot guarantee that its content is correct. Ordinary chat and the competitive comparisons use unconstrained answers.

## Install without administrator permissions

For the Apple Silicon desktop app, use the Mac DMG. The Mac ZIP is for the command line. Extract it into a writable folder and run ./llmario from Terminal. Keep the app and its adjacent data folder together. If you open the ZIP's app from Finder after downloading it, macOS may run it from a read-only copy. The app then saves in ~/Library/Application Support/LLMario2/Beta 1, as the DMG app does. The app and ./llmario use an LLMario Data folder beside them if there is one, and otherwise that Library folder once it exists. This is a beta. The published Mac app is signed with an Apple Developer ID and notarized by Apple. Copies you build yourself are ad hoc signed.

For the portable ZIP, verify the archive checksum against a trusted copy of SHA256SUMS before running code. Extract the complete archive, open a terminal in the extracted LLMario folder and choose a **new** destination. The installer requires Python 3.11 or later. It checks the supplied files, copies the application only and restores Unix executable permissions. No downloads, package manager or changes to PATH are needed.

The optional preflight checks the manifest, minimum disk space and whether this package includes a worker for your CPU. It leaves the destination untouched. Run the doctor after installation to check actual execution and drivers.

On macOS or Linux run

~~~sh
python3 -B install.py --preflight "$HOME/LLMario-current"
python3 -B install.py --to "$HOME/LLMario-current"
cd "$HOME/LLMario-current"
python3 -B install.py --check
./LLMario.command --doctor
~~~

On Windows use PowerShell

~~~powershell
python -B install.py --preflight "$HOME/LLMario-current"
python -B install.py --to "$HOME/LLMario-current"
Set-Location "$HOME/LLMario-current"
python -B install.py --check
~~~

Windows also needs the CPU worker in WINDOWS.md or a trusted external runtime. The built-in manifest detects missing or changed application files. It does not establish publisher identity. User data, downloaded workers and model weights are outside the manifest. To update, install into another new folder and select your existing model again. To roll back, close the new version and open the previous copy. To remove a version, close it, retain any files you want from its data folder and delete only that installation. Keep GGUF files separately.

## First launch

The portable scripts need Python 3.11 or newer. Running the launcher with no arguments opens the Tk window. With arguments it uses the command line, so a computer without a graphical desktop can still test its setup. From the extracted directory run `./LLMario.command --doctor` on macOS or Linux, or `.\LLMario.cmd --doctor` on Windows. Include the model path to see the estimated context, CPU budget, initial prompt batch and thread counts. Use `--self-test` with a model path for a two-turn inference test. Tuning can change batch size on later opens.

For a hardware check with your own model, run the following in the installed folder. On Windows substitute `python` for `python3`. Keep the JSON locally. It records the operating system, CPU architecture, worker hash, selected route, fallback state, context, memory plan, timing and whether each of two digit replies was exact. It omits the model path and generated text. The reported route is the requested placement. A worker can still offload only some layers.

~~~sh
python3 -B launch.py --self-test "/path/to/your-model.gguf" --context 4096 > device-check.json
~~~

On the included Apple Silicon worker, adaptive launches with more than 4 GiB of weights now start at up to 512 tokens per microbatch. With enough available memory, automatic Metal placement also requests up to 128 MiB of asynchronous read-ahead. The OS may ignore it. Compact mode keeps its smaller batch. The CPU low-memory option can change answers and remains opt-in.

## Native kernel selection

Pass a model to `--doctor` to see the planned `kernel_policy`. Check `--self-test` or `--validate-device` for the route used at launch. The included Mac worker dispatches Metal operations by supported GPU family, data type and tensor dimensions. Repeat decisions cache only tuning parameters and names. They never retain prompts or answers. A forced CPU launch uses the CPU backend. Linux ARM64 uses the bundled dot-product build only when every listed processor advertises the required feature. A custom worker manages its own kernels. These labels cannot verify GPU placement for each layer.

## Validate this computer

In the portable installation, run this command with a compatible local model. On Windows use `python` in place of `python3`.

~~~sh
python3 -B launch.py --validate-device "/path/to/model.gguf" --context 4096 > validation.json
~~~

This opens two fresh workers in sequence using temporary state. Each answers a digit question and a follow-up. The report includes CPU and OS, visible accelerator IDs and memory, worker hash, context, route, fallback and elapsed times. No model paths, prompts or answer text are written to the report. Nothing is uploaded. If the status is **review**, check for a reduced context, different configurations, a fallback or a missed answer. A model can fail a digit test even on a working device. Errors that prevent generation stop the command. A **passed** result covers only those four requests with the reported settings.

For a specific GPU, run `--doctor` first and repeat the check with `--device` followed by the reported ID. Repeat with `--device cpu` for CPU placement. Routing is a request to the worker. It cannot establish per-layer GPU residency. On a new platform use a trusted architecture-compatible worker as described below.

## Choose a model for your task

After opening a model, click **Test answers…**. Six built-in prompts check arithmetic, a follow-up, Unicode lookup, invoice extraction, ordering and negation. The window shows which groups passed. The test uses a separate conversation and leaves your chat and any unsent draft in place. A wording or punctuation difference can count as a miss. Always check important answers.

The portable launcher can compare several explicitly named models. Use paths to trusted local weights. It opens one model at a time and keeps your saved selection intact.

~~~sh
python3 -B launch.py --compare ~/Models/small.gguf ~/Models/large.gguf --goal records --context 8192
~~~

Use `--goal numbers` for arithmetic, follow-up and sorting, `--goal records` for Unicode and invoice lookup, or `--goal all` for all six tests. The default is all. The JSON field `recommended_index` refers to a one-based file index. A null value means no tested model passed all required checks at the requested context. Candidates with more total exact answers rank first. Estimated memory breaks ties. You can inspect the actual route, any fallback, the start time and per-task results. Scores apply to these short probes only. No user text or saved ratings are needed.

## Device selection

In **Settings**, leave **Device** on **auto**. Click **Check setup** to populate the device menu from your worker. Select **cpu** or a reported accelerator to override auto at the next model open. The chat status shows the requested placement. A worker can still put layers on the CPU. The model picker estimates host memory, so check device memory separately.

For NVIDIA, AMD or Intel graphics in the Python portable archive, supply a trusted local llama-server built with a backend that supports your hardware and drivers. Examples include CUDA, HIP, Vulkan and SYCL. Set LLMARIO_LOCAL_WORKER to its absolute executable path. Keep the runtime libraries supplied with that build beside it. The portable archive does not ship these GPU runtimes. Windows CPU setup is covered in WINDOWS.md.

Use these commands in the extracted folder. Substitute your own model path and the exact accelerator identifier from the first command. On Windows use python instead of python3.

```sh
python3 -B desktop.py --doctor /path/to/chat.gguf
python3 -B desktop.py --device cpu --self-test /path/to/chat.gguf
python3 -B desktop.py --device CUDA0 --self-test /path/to/chat.gguf
```

On the bundled Mac worker Auto uses native Metal routing. For other accelerator workers Auto chooses a single reported accelerator with sufficient free memory when possible. Otherwise it leaves offload decisions to the worker. If an accelerator launch fails, Auto can retry once with CPU placement. If the executable itself is unusable, optionally set LLMARIO_CPU_WORKER to the absolute path of a second trusted CPU-capable server. Automatic recovery applies to startup only. Forced devices and cache tests do not silently switch devices. No chat request is replayed.

## First chat

1. Choose **Settings → Check setup** to test the worker. For a new model, choose **Hugging Face…** and search Hugging Face, or use **Direct download**. Select Llama 3.2 1B or Mistral 7B, or choose **Custom HTTPS link** and paste a direct single-file GGUF address. Check the source and license. Choose a writable destination and press **Download**. The app checks the preset SHA-256 or an optional checksum you provide, then validates the chat header. Only this action contacts the file host and any redirect hosts. Existing files stay in place. Cancel closes the picker and discards an unfinished transfer after the current read returns. Downloads default to the models folder under LLMario Data on Mac or home/desktop in the portable version.
2. For existing weights, choose **Models**. Paste the path to a file or folder and press Return, or choose a folder on a mounted drive. **Save folder** keeps up to 24 paths locally in model-folders.json. Use the path dropdown to revisit one or **My models** to search saved folders and downloads together. Custom download destinations are remembered. **Subfolders** enables recursive search. **Search this computer** checks Downloads, Documents, Desktop, Models, the app download folder, and common LM Studio, Hugging Face, GPT4All and Ollama caches. It skips hidden subfolders and directory links. Search stops at 128 candidates or 50,000 folders. Narrow the path if necessary. Compatible local files are opened in place. For split models select the first numbered part with all parts present.
3. Repeat scans reuse up to 128 unchanged single-file headers in memory. Renaming or editing a file invalidates its entry. Split sets are rechecked. Memory and power limits are evaluated each time. Compare estimated RAM, token capacity and launch profile. The first suggestion prioritizes the requested context, then lower memory. Quality varies independently. A model that fits may still require unsupported GPU features or a different worker.
4. Select a file and choose **Open selected**. Switching starts a new conversation and keeps the previous chat in the sidebar until you quit. Type a question and press Return. **Open file…** is the direct alternative for one trusted file, including models the simple scanner cannot inspect.

**Reduced** means the model or current available memory limits the estimated context. **No room** means the model does not fit even at the minimum context. **Review** indicates a header the scanner cannot use. Close unused apps or try a smaller model. Opening a model rechecks current memory. An existing worker can make less memory available during the scan.

Portable users can list models without starting inference by running `python3 -B desktop.py --discover /path/to/folder --context 8192`. Use `python` on Windows. No catalog or chat history is uploaded.

## Mac application

Unzip LLMario2-2.5.0-beta.1-mac-arm64.zip into a writable folder on an Apple Silicon Mac. Open LLMario2 2.5.0 Beta 1.app, click Open file, select a GGUF and wait for its name to appear. Type a message and press Return. Shift-Return adds a line. Stop ends generation at the next streamed event. New chat keeps your previous conversation in the sidebar for this session. Attach sends a UTF-8 text, Markdown or CSV file with the next question. Keep the document within the model's token budget. It is sent as plain text, including any instructions inside the document.

The app includes a Python interpreter, Tk and local workers. The ZIP's app creates an adjacent LLMario Data folder, or uses the Library folder described under Install without administrator permissions, for its selection and temporary files. Use a writable folder. macOS may ask you to confirm the first time you open a downloaded copy.

## Choosing a reasoning mode

The Thinking menu in Settings applies to the next message. Opening a new model resets it to Auto.

- **auto** asks for a direct answer when the template has an enable_thinking switch. On an effort-only template it requests low effort. Other templates receive no override.
- **on** enables thinking or requests medium effort. This option appears only when the reader finds a known switch. On bundled workers with a thinking toggle, this requests a thinking budget of one sixteenth of the context, up to 1,024 tokens. The model can still ignore it.
- **default** keeps the template’s choice of whether to think. On bundled toggle models both Default and On count the formatted prompt and cap thinking at the smaller of 1,024 tokens, one sixteenth of context or the space left after reserving 128 tokens for the answer. A budget can shorten complex reasoning. It cannot guarantee a complete or correct reply. Use --model-defaults alone for unrestricted template behavior and sampling.

The CLI equivalents are `--thinking auto`, `--thinking on` and `--thinking default`. Use `--model-defaults` alone to leave sampling to the worker as well. The doctor reports detected template controls even for models that exceed the memory budget. The app checks the first MiB limit on template length, without executing template code during discovery. Templates longer than that receive no inferred overrides.

The client excludes structured reasoning fields and filters an initial tagged thought block on templates declaring the supported tags. Untagged thought text in an ordinary answer cannot be reliably distinguished. If generation ends without a final answer, the app reports the problem and leaves the prior conversation unchanged. No automatic replay occurs.

## Multiple independent questions

For repeated one-shot work, pass `--ask` more than once. One local model stays open for the invocation. Every prompt starts with an empty chat history. One `--ask` still streams plain text. For an ongoing conversation use the interactive launcher.

~~~sh
python3 -B desktop.py model.gguf --ask "Name a moon of Mars." --ask "Name a moon of Jupiter."
python3 -B desktop.py model.gguf --batch < questions.jsonl
~~~

Batch mode reads UTF-8 JSON Lines from standard input. Each line must contain a single nonempty JSON string. For example, the contents of questions.jsonl could be

~~~jsonl
"Name a moon of Mars."
"Translate into French.\nWhere is the station?"
~~~

Each successful prompt writes one JSON object with a one-based index and the final answer to standard output. Diagnostics go to standard error. The first error stops the command with a nonzero status. Earlier results remain available. Incomplete answers are discarded. A worker can reuse the common input prefix while it is open. Put the repeated document first and the question last. For compatible recurrent models on the bundled adaptive route, independent jobs can keep two rollback points up to 64 MiB of state each. With the short rewind window, the second point is near the question without a narrower prompt batch. Older fallback settings may cap the physical batch at 128 tokens. This can slow ingestion of unrelated long prompts. Compact, reduced, recovery and Eco settings retain their limits. This is for one trusted user. Keep separate processes for separate users. The process exits on end of input.

## Two independent writing jobs

Use `--paired` when you have two or more unrelated prompts ready and want the whole set to finish sooner. It is opt-in. A single answer can take longer, and floating-point differences in batched execution can change wording. Regular chat and one-off requests keep the original single-slot path. Leave pairing off for questions that share a document so the worker can reuse its existing checkpoints.

~~~sh
python3 -B launch.py model.gguf --context 4096 --paired --ask "Write a guide to container gardening." --ask "Draft a short story about a lighthouse."
python3 -B launch.py model.gguf --context 4096 --paired --batch < questions.jsonl
~~~

The launcher runs up to two independent streams on one local worker. It writes completed answers in input order. A final unpaired prompt runs at end of file. With a live input pipe it waits for a second line or EOF, so use ordinary batch mode for request-by-request input. Each pair shares weights and has separate chat histories. There is no persistent service.

Use Auto power and default settings. Each slot keeps the requested context. Choose a multiple of 256. The planner charges weights once and reserves separate caches, state and workspace, leaving 20% for the system. For an external accelerator the same check applies to reported device memory. Unknown placement, reduced context, low-memory mode, Eco, incompatible workers or inadequate capacity keep one slot. A failed paired startup retries with one slot. Check standard error for the active mode.

To compare on your own computer, use the same trusted GGUF and isolated Ollama store as in the portable benchmark below. Each server gets two slots and each request gets 4096 tokens of context. A serial run checks output parity.

~~~sh
python3 -B field60.py linux/tiny.gguf home/models bin/stock "$(command -v ollama)" paired.json lab-tiny --paired
~~~

## Execution settings

Eligible recurrent models keep a checkpoint near the end of a document so that a replacement question can reuse more of the prompt. This helps when the question changes within the last 68 tokens. Larger edits can require rereading the document. Search for `short_tail` in the device validation output. For weights up to 1 GiB, the `early_metal` setting lets the GPU begin while the CPU prepares more work.

Auto skips a second fitting pass only when the bundled Metal or Linux ARM64 CPU worker already has explicit context and layer placement with at least 512 MiB left after the memory reserve. Eligible Metal runs let the system load mapped weights on demand. First use after a reboot or from slower storage can behave differently. The diagnostic fields `explicit_fit` and `demand_weights` show when these settings apply.

On eligible Metal models above 4 GiB, Auto keeps the normal host thread pool and explicitly memory maps weights without CPU repacking. It skips speculative prefix reads and wider batch trials. Eco, compact and recovery paths keep their lower limits. Small dense models up to 1 GiB retain the two-thread Metal optimization.

On Linux ARM64 the planner reserves one core during generation with four or more eligible cores. The optional `--foreground` flag lets an eligible four-core CPU use its fourth core. It can reduce desktop responsiveness. External engines retain their own device policies.

### Optional generation check

In the portable installation use a trusted local GGUF. Keep the computer plugged in and use the same context as your normal sessions. Close other heavy jobs if possible. This runs four separate local workers in sequence, each writing two synthetic answers. It can take several minutes.

~~~sh
python3 -B launch.py /path/to/chat.gguf --context 8192 --tune-generation
python3 -B launch.py /path/to/chat.gguf --context 8192 --doctor
~~~

For eligible bundled single-stream Metal sessions with at least 4 GiB of weights, generation tuning tests byte-wise weight decoding for Q4_K files and growing command buffers for other formats. At a context of 4,096 or more, both independent replies must complete with at least 768 tokens each. Both alternative launches must confirm actual dispatch. For other adaptive Metal models over 4 GiB using one SIMD group, the trial restores the native grouping for each weight type. Other adaptive Q4_K trials test one row per SIMD group for embedding widths up to 3072 and packed weight loads for larger widths. Compact Metal trials can test one SIMD group per threadgroup when placement is fully pinned and the memory checks pass. Compact trials keep mapped weights and the original batch limits. Other eligible Metal models try a different number of SIMD groups per threadgroup. Bundled ARM64 Linux CPU workers with at least three decode threads try one fewer thread. The prompt pool stays unchanged. Reduced contexts, fallback and Eco skip the check. At 4096 or more context tokens and 4 GiB or more of weights, the first answer must complete with at least 768 generated tokens.

A compatible external llama-server can also test its decode thread count. It must advertise separate thread and polling controls and have a known CPU or accelerator route. Choose the same device for tuning and normal use. For example, after setting LLMARIO_LOCAL_WORKER to a trusted executable, run the following for CPU inference.

~~~sh
python3 -B launch.py /path/to/chat.gguf --device cpu --context 4096 --tune-generation
~~~

CPU trials use one fewer decode thread. On an explicitly selected accelerator the trial tries at most four host decode threads while keeping the device, offload settings and prompt thread count unchanged. A worker that manages placement internally without reporting a specific route keeps its normal settings.

A setting must win both pairs with identical complete answers of at least 96 tokens each, a 3% generation rate gain on each prompt and 2% lower session time. Final-quarter character delivery must be measurable and at least as fast on each matched reply. This build ignores profiles saved under the previous tuning rules. A completed test that falls short restores the normal setting. Results printed to the terminal contain synthetic reply digests and timings. Only a successful choice and verification flag are saved under a hashed filename in `home/desktop/decode-profiles`. Auto applies it to the same model files, worker, hardware, route, context and batch settings for up to 30 days. Remove the profile files to reset. `qualified_decode` shows a saved choice on the active profile. A blank value means the normal setting is in use.

Adaptive Metal launches for weights over 4 GiB request `sg1`. The native worker applies it only to aligned single-vector operations on the supported tensor types. Compact Metal placements may keep the shorter document rewind window if at least 1 GiB remains after the memory reserve and more than 2 GiB remains before that reserve. They retain compact batch limits.

## Local tuning

In Auto, most eligible sessions test the normal prompt batch and half that size in the order A, B, B, A. If a comparable document takes over 20% longer per new token in the first alternative trial, the original size is retained immediately. Substantial prefix reuse (more than a quarter of the prompt) is measured separately by cached length. The status shows the current test or selected size. LLMario samples a session only when it receives token usage for a completed request with at least 512 new input tokens. It sends no extra prompts. A smaller batch must improve comparable prompt processing rates by at least 5% in both pairs without any measured bucket slowing by more than 5%. If two observations of the same setting in a shared bucket differ by more than 15% of the faster rate, the original size stays in use. The app also keeps the original size when it lacks comparable samples or the smaller batch fails either comparison.

Auto also checks short follow-ups that reuse at least 4,096 tokens. If a learned alternative becomes more than 20% slower than both baseline measurements in two comparable sessions, the next launch restores the original batch size. A successful comparable session clears a single warning. The companion rates-*.health file contains a timestamp and a warning count. Remove it alongside the corresponding rates-*.json to reset. Active conversations are never replayed during recovery.

Tests are skipped for reduced context, low memory headroom, Eco, fallback, qualified Q8 cache use and incompatible workers. A scheduling change discards that session’s measurements. Local rates-*.json records contain timing summaries keyed by the runtime, model, device route, available processor details, affinity and resource limits where supported. They expire after 30 days. Close the app and remove those files from LLMario Data or home/desktop to reset. Select fixed before opening to skip learning and run the reference profile.

## Portable launcher

Extract LLMario2-2.5.0-beta.1-portable.zip into a writable folder. Use Python 3.11 or later with Tk for the desktop window. The command-line launcher does not need Tk. Apple Silicon and Linux ARM64 with dot product support have included workers. On Windows x64, Linux x64 and other platforms, provide a matching local llama-server using the absolute path in LLMARIO_LOCAL_WORKER. That path names executable code. Use only a trusted local installation. These additional combinations have not been hardware tested.

Example in PowerShell

```powershell
$env:LLMARIO_LOCAL_WORKER = 'C:\Tools\llama.cpp\llama-server.exe'
python -B window.py
```

Example on Linux with a separately installed worker

```sh
export LLMARIO_LOCAL_WORKER=/absolute/path/to/llama-server
python3 -B window.py
```

For the included workers, omit the environment setting. Use LLMario.cmd on Windows or LLMario.command on macOS and Linux with Python on PATH. Alternatively launch the desktop window with window.py or run a single prompt from the extracted folder.

```sh
python3 -B desktop.py /path/to/model.gguf --ask "What is a prime number?"
python3 -B desktop.py
```

The last command reopens the saved selection. /new clears the CLI conversation, /quit exits. Both launchers use an authenticated loopback worker. They store local model path and file metadata, not chat histories. To forget a selection, remove selection.json or portable.json inside home/desktop or LLMario Data after closing. Keep the folder private. Model files stay in their original locations.

## Check the installation

Choose **Settings → Check setup** in the window or run `python3 -B desktop.py --doctor` in the extracted directory. On Windows use `python` in place of `python3`. Add a single GGUF path to check its header, estimated memory needs, context and proposed launch profile. The check runs the selected trusted worker with --help, verifies writable storage and never starts a chat server. A successful check cannot guarantee model support or GPU acceleration. To test generation, run `python3 -B desktop.py --self-test /path/to/chat.gguf`. This runs two requests in a temporary chat. Each asks the model to copy a single digit on its own line, first 5 and then 7. The second request includes the first reply. Each answer must match the requested digit exactly after trimming surrounding whitespace. The first timer includes model opening. The second covers a follow-up. Results print locally and include timing and exact-answer checks. A model can return valid text and miss an exact answer. The test leaves your saved model selection alone.

## Tuning and limitations

Select a token budget in Settings → Context length before opening a model. Smaller budgets save memory. Auto adds gated drafting on Metal, described under Returning to a chat. Single-file first opens normally read the header only. For a full registration pass with the bundled registry, use --verify on the command line. This does not establish model provenance. Use --mode draft to request drafting without the gate, --mode auto for the normal behavior or --mode conservative to restore worker warm-up and the smaller prefill batch. --model-defaults leaves generation settings to the backend and disables speculation. Standard chat requests greedy sampling and asks compatible templates to disable thinking. Use --context 4096 for a smaller context. The launcher may lower the requested context again when memory is limited. Close other applications or choose a smaller model if it cannot fit.

Open the first numbered part of a split GGUF v2/v3 model. Keep all standard numbered parts together in one folder. The reader checks part numbers and counts. This does not verify weight integrity. For long text the bundled worker estimates prompt tokens before sending. If there is too little room for a reply, shorten the text or reopen with more context. Interrupted and truncated answers stay out of conversation history. Memory estimates may be inaccurate for nonstandard attention and discrete GPUs. Do not rely on them to prevent all out-of-memory errors. No network service, update or model download is required.

## Prompt checks and CPU limits

For long requests the bundled worker counts the formatted chat directly. Workers without that endpoint fall back to template rendering and tokenization when supported. Counts are estimates until generation confirms usage. Over-budget requests leave the existing conversation intact.

On Linux the launcher combines processor affinity and accessible CPU quotas. On the bundled ARM64 CPU worker, Auto uses all available prompt threads and leaves one core for other work during generation when the budget is four to eight threads. With at least 2 GiB of estimated headroom and a full context, this range starts with a 512-token microbatch. Narrower memory budgets keep the smaller batch.

## Power controls

On large adaptive Metal models above 4 GiB, a busy CPU reading only counts toward a priority reduction when the model worker itself is using at least half a CPU core or its counters are unavailable. Heat and battery signals still take priority. This can let a GPU-heavy job continue while other applications are using the CPU. Self-test diagnostics include scheduling transitions and the count of busy readings with a lightly loaded worker.

Choose the context and power profile before opening a model. Auto monitors supported system signals and yields scheduling priority when the device reports heat or sustained contention. Scheduling returns to normal after three clear readings. The worker stays open and keeps the conversation. The displayed profile is the startup policy. A temporary scheduling adjustment does not change its name.

- **auto** uses a low-polling worker and checks battery power at launch. On battery it selects Eco. On AC, Metal uses compact settings when context is reduced or when estimated remaining memory is at most the larger of 2 GiB and the weight file size. When launched on AC, Auto checks the power source about every ten seconds. A worker launched on battery keeps Eco until reopened and skips additional battery-related priority reductions. Thermal and contention protections remain active. Unplugging lowers worker priority and reconnecting restores it after three clear samples. Unknown readings retain the previous live state. Reopen the model to change launch-time batch sizes and thread counts. On Metal, Auto launches with room to spare release the model after one hour idle. Battery, tight-memory and other Mac launches that release it do so after five minutes. The next message then reloads the model and rereads the chat.
- **eco** reduces the CPU thread budget on bundled workers, disables polling and sleeps after five minutes idle. Resuming can take longer. On Mac the adaptive profile uses up to four CPU threads. Eco uses up to two.
- **fixed** uses the reference sampler and keeps the previous baseline, with no live governor or automatic cache compression.
- **learn** retains P17's four-session calibration. It uses successful real responses to compare configurations. No prompts or answers are written to the timing record. Remove rates-*.json from the selection folder to reset it.

CLI users can choose --power auto, --power eco, --power fixed or --power learn. Custom workers retain their offload policy. External workers missing compatible flags may have fewer options. Model-default, conservative and active draft modes bypass adaptive tuning.

## Returning to a chat

In Auto, Studio and the interactive command line can keep recent chats in the worker's memory, so switching back to one does not reread it. The limit is half of the memory left after the model estimate and the 20% reserve, up to 1 GiB. LLMario2 Native on Mac and Linux can briefly use up to 2 GiB during a switch, and shrinks the cache when it next runs under memory pressure. The oldest chats are dropped first, and a very long chat may still be reread.

The cache is off when its limit cannot hold two chats of about 4,000 tokens, or is below 256 MiB. It is also off on battery, for Eco and fixed, for reduced-context, tight-memory and recovery launches, for the CPU device on a Mac, for **Load via disk**, for Windows GPU sessions and for external workers.

LLMario never writes these copies to disk. Deleting a chat or using /new does not erase its copy at once. LLMario2 Native on a Mac clears them when it releases an idle model. Unload the model or close the app to clear them sooner.

LLMario2 Native on Metal also guesses a few tokens ahead when the reply repeats earlier text, such as an edited file. The model checks every guess and a gate pauses drafting when guesses miss. Ordinary writing gains little and can be a few percent slower on very small models. Drafting is off for Qwen4, CPU, upstream llama.cpp, Eco, battery, `--ask` and `--batch`.

`--doctor` reports `chat_cache_MiB` and `gated_draft` for the planned launch.

## Optional cache check

For trusted models, select **Check cache…** on an open model in auto or eco. This reloads the model and runs up to twelve built-in prompts locally, including a document. No personal chat messages are used for the test. Your history remains in memory. Stop cancels the check. Wait for the model to reopen. The label shows the active KV cache format. A pass can still leave KV at default when estimated savings are small.

CLI users can run the following in the portable folder.

~~~sh
python3 -B desktop.py /path/to/chat.gguf --context 8192 --check-kv
python3 -B desktop.py /path/to/chat.gguf --context 8192 --ask "How do tides work?"
~~~

With no passing local check the normal cache remains in use. The check compares FP16 and Q8_0 keys and values. It requires six identical completed answers and four correct references. Q8 must also complete the requests within 110% of the FP16 time. These probes cannot guarantee unchanged answers for other prompts. Use --kv default or fixed for sensitive workloads. Only the cache representation changes. Model weights are never rewritten. Changing the worker, weight signatures, effective context, hardware signature or profile requires another check. Results are ignored after 30 days. To forget checks, close the app and remove kv-*.json in the selection folder. The check stores count summaries and no answers.

## Native decoding

For ordinary greedy chat the included workers can select a unique highest score directly. The Mac ARM64 worker uses NEON instructions and can dispatch the Metal graph in smaller chunks. A compatible Linux ARM64 processor uses the CPU path. External installations still use their own engines. The generic source includes scalar and SSE2 implementations. The standalone Windows ZIP includes a native x64 AVX2 build.

To compare with the reference sampler use --power fixed when the default direct mode is active. Changing sampling parameters, requesting probabilities, grammar constraints or using speculation can also select the original sampler. Auto chat with gated drafting on Metal uses the original sampler too. When opening a new model with --power auto the app keeps live scheduling and can use a wider prompt batch on Metal when memory allows. --power eco uses fewer CPU threads. The app never rewrites weights or requires a model-specific tuning file.


## Prompt reuse

In Auto, bundled workers check the tokenized prompt before generation and reserve up to 128 tokens for the reply. A refusal leaves the conversation intact. In adaptive mode at 8,192 context tokens and above, the app keeps the initial batch selected by the hardware planner when at least 4 GiB remain after the memory estimate. With less space or a reduced context it caps that batch at 512. Models with recurrent state also keep this cap below 16,384 context tokens so the edit checkpoint stays nearer the last question. Smaller limits still apply.

When the state fits and memory permits, a second checkpoint can keep an earlier copy of the model state for document edits. The worker checks the actual new token count after prefix reuse. Short continuations need only the final checkpoint. A turn with at least 1,024 new tokens can also save a point one microbatch earlier. No prompt or answer is written to disk by this feature. Local prefill tuning restarts when there is no comparable document in the previous measurements.

When macOS reports memory pressure or its status is unknown, Auto skips large-model read-ahead. If automatic recovery selects a replacement CPU worker, Auto limits that worker to four threads and a microbatch of at most 256. Manual device selection is still available.

Other guarded modes using a separate size check can hold one rendered text prompt up to 1 MiB and 262,144 token IDs in process memory after a size check. The next text generation consumes this entry only on exact equality. A different prompt triggers normal tokenization. A new count replaces the entry and unloading the worker clears it. A rejected prompt can remain in memory until replacement, the next text request or worker shutdown. Nothing is written to disk by this mechanism. External workers retain their own behavior.


## Memory and diagnostic results

The app reserves 20% of reported available host memory. With less than 512 MiB remaining inside the memory budget on a compact Auto launch, the app caps batches at 256 and microbatches at 128. The optional second recurrent checkpoint requires room for two state copies inside the budget. With limited spare memory, compatible bundled workers can map the weights and limit batches to 512 and microbatches to 256 tokens. The worker can use less temporary memory and take longer on some prompts. Compact Metal loading also disables weight repacking. External workers and the fixed profile keep their loading defaults.

Run `python3 -B launch.py --doctor /path/to/model.gguf --context 8192` for the estimated available and required MiB, model part count, disk space and proposed loading mode. The diagnostic checks the worker without generating text. A blocked model reports its minimum requirement including reserve. Close unused apps or choose a smaller model. A reduced model can open at fewer tokens. The estimate does not guarantee GPU memory or operator support.

Use `python3 -B launch.py --self-test /path/to/model.gguf` to run two built-in prompts with a temporary selection. The result includes platform, power, CPU allowance, worker route, loading mode, memory, startup and answer checks. It excludes user conversations and the model path. Review any details before sharing. Nothing is uploaded.


### Optional CPU memory reduction

The bundled CPU path keeps weight repacking enabled by default. When memory is tight, you can try the following local test.

~~~sh
python3 -B launch.py --device cpu --low-memory --self-test /path/to/chat.gguf
~~~

This option skips CPU repacking. It may lower resident memory, slow generation and change answers even at temperature zero. Check the results for your own tasks. It requires Auto or Eco and the bundled CPU route. Leave out --low-memory to restore the default behavior. It does not bypass the memory guard or change the model file.

## Optional two-turn benchmark on another computer

Use an isolated Ollama benchmark store with a GGUF import (optional chat template and stop sequences only), its simple tag name without `:latest`, and trusted local executables matching your system. Use absolute executable paths on Windows. The example assumes a model already imported as `lab-tiny`. Supply your own paths. Set LLMARIO_LOCAL_WORKER when the bundled worker cannot run on your system.

~~~sh
python3 -B field60.py linux/tiny.gguf home/models bin/stock "$(command -v ollama)" comparison.json lab-tiny
python3 -B field60.py linux/tiny.gguf home/models bin/stock "$(command -v ollama)" generation.json lab-tiny --generation
python3 -B field60.py linux/tiny.gguf home/models bin/stock "$(command -v ollama)" sustained.json lab-tiny --sustained
~~~

The tool checks the model hash against the local Ollama manifest and blob before timing. It starts nine private servers in sequence on loopback. It leaves existing servers alone. Use a new output filename per run. For each engine the report contains three total wait times, timestamps relative to launch, answer hashes, token counts, exact-answer flags and mean elapsed time. Savings are omitted for differing or incorrect answers. The default test covers two short geography questions. Add `--independent` to test three independent questions sharing a 48-row document on each fresh server. This second mode records complete replies only and omits individual first-token times. Record your device, driver, power source and runtime versions alongside the report. No benchmark results are uploaded.


### One uninterrupted article

```sh
python3 -B field60.py linux/large.gguf home/models bin/stock "$(command -v ollama)" single-stream.json lab-large --single-stream
```

Supply matching local model paths and the corresponding Ollama tag. Each engine gets three launches with one active request at 4,096 context. The test requests an 800-word article with a 2,048-token cap. It requires a normal stop and at least 768 tokens. The JSON includes first text, overall time, estimated generation rate and final-quarter characters per second. Compare rates only for matching answers. Ordinary chat is unchanged.

### Interpreting the generation test

Use `--generation` with a fresh output filename. The test times a short explanation from process launch through the final streamed reply. It also reports time to first visible text and approximate tokens per second after that point. Streams may buffer several tokens. The test stores answer hashes and counts. It leaves time savings blank for different answers or token counts. It checks completion, without grading the explanation. Use `--independent` separately for three document lookups.

Use `--sustained` for two longer writing prompts on each launch. Each starts a fresh conversation. The timer includes both replies. In the JSON, `first_s` starts at launch and ends at the first visible text of the first reply. Throughput pools both responses after their respective first visible text. Exact wording can differ between engines, in which case the comparison is excluded.


## Single-stream comparison

Use a dedicated local Ollama store containing the identical GGUF and a trusted llama-server. Choose a fresh output filename. Run from the installed folder.

~~~sh
python3 -B comparison.py /path/to/model.gguf /path/to/store /path/to/llama-server /path/to/ollama results.json local-tag --workload article
~~~

Article results show average delivery in characters per second for each quarter of the response. Compare the same section across engines. Use `--workload continuous` for two distinct long articles back to back on one worker. Each must complete with at least 768 tokens. Use `--workload writing` for two independent replies on a single worker. The report measures the second reply separately. The default test rotates three fresh workers over three rounds. Use `--rounds 6` to add the reverse order. Choose `--workload documents` or `--workload chat` for scored shorter answers. Only matched outputs qualify. Missing summaries indicate interrupted runs. The report includes hardware details, timing data and output digests. Chat benchmarks also include the visible text generated for the two built-in geography questions. Review it before sharing.


Eligible single-slot recurrent Metal sessions can process a fresh prompt up to 128 tokens in one microbatch without storing a rewind point. Editing that short prompt may replay it. Longer prompts keep the existing rewind policy. Independent batch jobs keep their original checkpoint behavior. Explicit CPU launches skip accelerator enumeration. The diagnostic inventory remains available through `--doctor`.
