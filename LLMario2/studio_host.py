"""Shared Studio host. The existing worker loop owns all engine sessions and turns."""
import json
import os
from pathlib import Path
from release_version import APP_NAME, LABEL
import model_controls
import queue
import shutil
import subprocess
import tempfile
import threading

if os.name == "nt":
    from PySide6.QtWidgets import QApplication, QFileDialog
else:
    import AppKit as ns
    import WebKit
    import objc
import hub_models
import library
import model_fetch
import model_storage
import model_move
import personal as pc
import web_research as web

UI = (Path(__file__).resolve().parent / "studio").resolve()


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as out:
        json.dump(value, out, indent=2)
    try:
        os.replace(out.name, path)
    finally:
        Path(out.name).unlink(missing_ok=True)


def read_json(path, default):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def choose(kind, initial=None):
    if os.name == "nt":
        directory = str(initial or Path.home())
        if kind == "folder":
            # Passing a missing path as the constructor's directory can
            # prefill the filename box with "models" on Windows.
            panel = QFileDialog(None, "Choose folder")
            initial_dir = Path(directory)
            if not initial_dir.is_dir():
                initial_dir = next((d for d in initial_dir.parents if d.is_dir()),Path.home())
            panel.setDirectory(str(initial_dir))
            panel.setFileMode(QFileDialog.Directory)
            panel.setOption(QFileDialog.ShowDirsOnly, True)
            if not panel.exec():
                return None
            selected = panel.selectedFiles()
            path = selected[0] if selected else panel.directory().absolutePath()
        else:
            pattern = "Model (*.gguf)" if kind == "model" else "Document (*.txt *.md *.csv)"
            path = QFileDialog.getOpenFileName(None, "Open", directory, pattern)[0]
        return Path(path) if path else None
    panel = ns.NSOpenPanel.openPanel()
    folder = kind == "folder"
    panel.setCanChooseDirectories_(folder)
    panel.setCanCreateDirectories_(folder)
    panel.setCanChooseFiles_(not folder)
    panel.setAllowsMultipleSelection_(False)
    if folder:
        panel.setPrompt_("Choose folder")
    else:
        panel.setAllowedFileTypes_(["gguf"] if kind == "model" else ["txt", "md", "csv"])
    if initial and Path(initial).is_dir():
        panel.setDirectoryURL_(ns.NSURL.fileURLWithPath_(str(initial)))
    if panel.runModal() == ns.NSModalResponseOK:
        return Path(panel.URL().path())


def model_row(entry, args, memory):
    """Budget RAM separately from the complete GGUF size on disk."""
    model = entry.model
    row = dict(entry.summary(), path=str(entry.path), title=entry.title,
               size=(model or {}).get("size_bytes", 0), mapped=False)
    if not model:
        if entry.path.name.lower().startswith("mmproj") and entry.detail=="No embedded chat template":
            row["detail"]="Vision projector for a matching multimodal model. Cannot chat independently."
        return row
    device = args.get("device", "auto")
    mapped = pc.mapped_cpu_model(model)
    # Honor explicit placement. Automatic may fall back to a disk-backed CPU
    # plan only when the normal plan cannot even fit the minimum context.
    candidates = [mapped] if device == "cpu-mmap" else [model]
    if device == "auto" and mapped is not model:
        candidates.append(mapped)
    for candidate in candidates:
        try:
            plan = pc.plan(candidate, memory, args["context"])
        except MemoryError:
            continue
        disk = candidate is not model or device == "cpu-mmap"
        tokens = plan["context"]
        label = "Memory-mapped CPU · " if disk else ""
        required = pc.admission(candidate, tokens)
        row.update(context=tokens, mapped=disk, estimated_mib=plan["estimated_bytes"] // pc.M,
                   status="Reduced" if plan["reduced"] else "Fits",
                   detail=f"{label}~{required/2**30:.1f} GiB RAM incl. reserve · {tokens:,} tokens")
        return row
    minimum = pc.admission(candidates[-1], 512)
    hint = " Try CPU (memory mapped) in Settings." if device not in ("auto", "cpu-mmap") and mapped is not model else ""
    row.update(context=0, status="No room", estimated_mib=0,
               detail=f"Needs ~{minimum/2**30:.1f} GiB RAM for 512 tokens including reserve.{hint}")
    return row


class Studio:
    def __init__(self, state, engine_loop):
        self.state = state
        self.state.mkdir(parents=True, exist_ok=True)
        self.jobs = queue.Queue()
        self.events = queue.Queue()
        self.stop = threading.Event()
        self.cancel_download = threading.Event()
        self.closing = False
        self.folders = state / "model-folders.json"
        self.prefs = state / "studio.json"
        self.settings = read_json(self.prefs, {})
        # The previous picker used "llamacpp" for the optimized Native build.
        if self.settings.get("engineVersion")!=2 or self.settings.get("backend") not in pc.ENGINES:
            self.settings.update(backend="native",engineVersion=2)
        self.current_model = None
        self.profiles = state / "model-controls.json"
        self.saved_profiles = read_json(self.profiles, {})
        self.destination = model_storage.initial(self.settings.get("folder"), state / "models")
        self.picked_folder = None
        self.move_plan = None
        self.moving = False
        self.entries = {}
        self.variants = {}
        self.transfer = None
        self.histories = {}
        self.web_keys = {}
        self.source_urls = {}
        self.web_options = dict(provider="SearXNG",cache=True,allow=[],block=[])
        self.web_options.update(self.settings.get("web",{}))
        self.images=None
        self.media_busy=False
        self.active = None
        self.worker = threading.Thread(target=engine_loop, args=(self,), daemon=False)
        self.worker.start()

    def download_folder(self, data):
        # Only accept the configured default or a native picker selection.
        selected = data.get("destination")
        if selected is None or selected == str(self.destination):
            return model_storage.destination(self.destination)
        if self.picked_folder is None or selected != str(self.picked_folder):
            raise ValueError("Choose the download folder again.")
        return model_storage.destination(self.picked_folder)

    def save_preferences(self, changes, destination=None):
        updated = dict(self.settings, **changes)
        if destination is not None:
            updated["folder"] = str(destination)
            if destination != self.destination:
                updated["previousFolder"] = str(self.destination)
                self.remember(self.destination)
        save_json(self.prefs, updated)
        self.settings = updated
        if destination is not None:
            self.destination = destination

    def remember(self, folder):
        folders = read_json(self.folders, [])
        save_json(self.folders, list(dict.fromkeys([str(folder), *folders]))[:24])

    def scan(self, roots, args):
        roots = [Path(p) for p in roots if Path(p).exists()]
        mapped = args.get("device")=="cpu-mmap"
        entries = library.scan(roots, args["context"], args["power"], recursive=True, mapped_cpu=mapped)[1] if roots else []
        self.entries.update({str(e.path): e for e in entries})
        memory = pc.available()
        return [model_row(e, args, memory) for e in entries]

    def preview_move(self):
        old = Path(self.settings["previousFolder"])
        new = self.destination
        groups, skipped = model_move.preview(old, new, list(self.entries.copy().values()), self.current_model)
        import uuid
        token = uuid.uuid4().hex
        self.move_plan = (token, old.resolve(), new.resolve(), groups)
        return dict(token=token, source=str(old), destination=str(new), skipped=skipped,
                    models=[dict(name=str(g.paths[0].relative_to(old.resolve())), size=g.size,
                                 parts=len(g.paths)) for g in groups])

    def move_models(self, plan):
        _, old, new, groups = plan
        moved, errors = {}, []
        for index, group in enumerate(groups):
            if self.cancel_download.is_set():
                errors.append("Stopped before the next model.")
                break
            path = group.paths[0]
            target = new / path.relative_to(old)
            self.events.put(("moveProgress", [index+1, len(groups), path.name]))
            try:
                if str(path) == self.current_model:
                    raise ValueError("Model is loaded")
                if model_storage.destination(old) != old or model_storage.destination(new) != new:
                    raise ValueError("Folder changed")
                if str(target) in self.saved_profiles:
                    raise ValueError("Destination already has model settings")
                model_move.move_group(group, old, new, self.cancel_download)
                moved[str(path)] = str(target)
            except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
                errors.append(f"{path.name} — {error}")
        # The UI thread updates profiles before publishing the result to the web view.
        self.events.put(("moveFinished", (moved, errors)))
        return dict(moved=moved, errors=errors)

    def background(self, request, work, transfer=False):
        def run():
            try:
                value = work()
                self.events.put(("result", [request, value, None]))
            except Exception as exc:
                self.events.put(("result", [request, None, str(exc)[:500]]))
        thread = threading.Thread(target=run, daemon=not transfer)
        if transfer:
            self.transfer = thread
        thread.start()

    def dispatch(self, op, data, request):
        if self.moving and op not in ("cancelDownload", "stop", "copy"):
            raise ValueError("Wait for the model move to finish.")
        if op in ("previewMove", "moveModels"):
            if self.transfer and self.transfer.is_alive():
                raise ValueError("Wait for the current transfer to finish.")
            if op == "previewMove":
                if not self.settings.get("previousFolder"):
                    raise ValueError("No previous model folder.")
                self.background(request, self.preview_move)
                return PENDING
            plan = self.move_plan
            if (not plan or plan[0] != data.get("token") or plan[2] != self.destination.resolve()
                    or plan[1] != Path(self.settings["previousFolder"]).resolve()):
                raise ValueError("The folder changed. Review the models again.")
            self.move_plan = None
            self.moving = True
            self.cancel_download.clear()
            def run_move():
                try:
                    return self.move_models(plan)
                finally:
                    self.events.put(("moveEnded", None))
            self.background(request, run_move, True)
            return PENDING
        if op == "storage":
            path = self.destination
            # Avoid blocking the UI on an external drive that is asleep.
            def storage():
                try:
                    if path == self.state / "models" and not path.exists():
                        disk = self.state
                    else:
                        disk = path
                    mount = next((p for p in (disk, *disk.parents) if p.is_mount()), Path(disk.anchor))
                    return dict(volume=mount.name or (mount.drive if os.name=="nt" else "Mac"), free=shutil.disk_usage(disk).free)
                except OSError:
                    return None
            self.background(request, storage)
            return PENDING
        if op == "resources":
            memory = pc.available()
            entries = self.entries.copy()
            return dict(memory=memory, models=[model_row(e, data, memory) for e in entries.values()])
        if op == "init":
            memory = pc.available()
            rows = read_json(UI / "models.json", [])
            for row in rows:
                row["minimum"] = (pc.runtime_bytes(row["approxBytes"]) * 5 + 3) // 4
            config = model_storage.preference()
            return dict(version=LABEL, models=rows, folder=str(self.destination), volume=config[0].name if config else None,
                        memory=memory, web=self.web_options,
                        settings=self.settings, worker=str(pc.STOCK if self.settings["backend"]=="llamacpp" else pc.WORKER))
        if op in ("modelControls","profileActive"):
            path=self.current_model
            if not path or data.get("path")!=path:
                raise ValueError("Load a model before changing its controls.")
            if op=="profileActive":return path in self.saved_profiles
            if "profile" in data:
                updated=self.saved_profiles.copy()
                values=model_controls.profile(data["profile"])
                if values==model_controls.DEFAULTS:updated.pop(path,None)
                else:updated[path]=values
                save_json(self.profiles,updated)
                self.saved_profiles=updated
            return model_controls.profile(self.saved_profiles.get(path,{}))
        if op=="mediaConfig":
            if self.media_busy:raise ValueError('Stop the image task before changing settings.')
            flags={k:bool(data.get(k)) for k in ('find','vision','create')} if data.get('enabled') else {}
            caps={}
            if flags:
                import media_studio
                caps=media_studio.capabilities()
                flags={k:v and caps[k] for k,v in flags.items()}
                if self.images is None:self.images=media_studio.StudioImages()
                self.images.flags=flags
            elif self.images:
                self.images.close()
                self.images=None
            config=dict(enabled=bool(flags),**flags)
            if flags:
                generator=data.get('generator') or self.settings.get('media',{}).get('generator','flux')
                if generator not in media_studio.GENERATORS or not caps.get(generator):
                    generator='flux' if caps.get('flux') else 'zimage' if caps.get('zimage') else 'flux'
                config['generator']=generator
            self.settings['media']=config
            save_json(self.prefs,self.settings)
            return dict(config=config,caps=caps)
        if op=='zImageStatus':
            import media_studio
            return dict(installed=media_studio.capabilities()['zimage'],
                        folder=str(media_studio.root()/media_studio.Z_FOLDER))
        if op=='mediaGenerator':
            if self.media_busy or not self.images or not self.images.flags.get('create'):
                raise ValueError('Enable image creation and finish any active image task first.')
            import media_studio
            name=data.get('generator')
            if name not in media_studio.GENERATORS or not media_studio.capabilities().get(name):
                raise ValueError('This generator is unavailable. Check your model volume.')
            config=dict(self.settings['media'],generator=name)
            save_json(self.prefs,dict(self.settings,media=config))
            self.settings['media']=config
            return config
        if op in ('mediaImport','mediaReveal'):
            if not self.images:raise ValueError('Image tools are off.')
            if op=='mediaImport':
                return self.images.import_image(data['encoded'])
            path=self.images.files[data['id']]
            if path.parent.name!='Creations':raise ValueError('Only saved creations can be revealed.')
            if os.name=="nt":
                os.startfile(str(path.parent))
                return
            ns.NSWorkspace.sharedWorkspace().activateFileViewerSelectingURLs_([ns.NSURL.fileURLWithPath_(str(path))])
            return
        if op == "appearance":
            if (data.get("theme") not in ("system", "alpine", "ember", "dusk", "midnight")
                    or data.get("font") not in ("classic", "system", "serif", "mono")):
                raise ValueError("Unknown theme or font.")
            appearance = dict(theme=data["theme"], font=data["font"])
            save_json(self.prefs, dict(self.settings, appearance=appearance))
            self.settings["appearance"] = appearance
            return
        if op == "settings":
            engine=data.get("backend",self.settings["backend"])
            if engine not in pc.ENGINES:
                raise ValueError("Unknown inference backend.")
            changes = {k:data[k] for k in ("power","context","device","thinking")}
            changes["backend"] = engine
            destination = self.download_folder(data) if "destination" in data else None
            self.save_preferences(changes, destination)
            return str(self.destination)
        elif op == "webSettings":
            provider=data["provider"]
            if provider not in web.PROVIDERS:raise ValueError("Select a search provider.")
            config=dict(provider=provider,cache=bool(data["cache"]),
                        allow=web.domains(data["allow"]),block=web.domains(data["block"]))
            if len(config["allow"])>10:raise ValueError("Allow up to 10 domains.")
            if provider!="SearXNG" and data.get("key","").strip():
                self.web_keys[provider]=data["key"].strip()
            if provider!="SearXNG" and not self.web_keys.get(provider):
                raise ValueError("Enter your API key for this session.")
            self.web_options=config
            self.settings["web"]=config
            save_json(self.prefs,self.settings)
            return config
        elif op == "clearWeb":
            web.clear_cache(self.state)
        elif op == "source":
            url=web.checked(self.source_urls[data["id"]],self.web_options)
            def launch():
                from urllib.parse import urlsplit
                web.public_address(urlsplit(url).hostname)
                if os.name=="nt":
                    import webbrowser
                    if not webbrowser.open(url):
                        raise ValueError("Could not open the browser.")
                    return
                import objc
                with objc.autorelease_pool():
                    if not ns.NSWorkspace.sharedWorkspace().openURL_(ns.NSURL.URLWithString_(url)):
                        raise ValueError("Could not open the browser.")
            self.background(request,launch)
            return PENDING
        elif op == "folder":
            path = choose("folder", self.picked_folder or self.destination)
            if not path:
                return None
            self.picked_folder = model_storage.destination(path)
            return str(self.picked_folder)
        elif op == "attach":
            path = choose("text")
            if path:
                with path.open("rb") as stream:
                    raw = stream.read(131073)
                if len(raw) > 131072:
                    raise ValueError("Choose a document under 128 KiB.")
                return dict(name=path.name, text=raw.decode("utf-8"))
        elif op in ("scan","common","file","add"):
            if op == "scan":
                roots = list(dict.fromkeys([self.destination, model_storage.default(self.state / "models"), self.state / "models", *map(Path, read_json(self.folders, []))]))
            elif op == "common":
                roots = library.locations(self.destination)
            else:
                path = choose("model" if op == "file" else "folder")
                if not path:
                    return []
                roots = [path]
                if op == "add":
                    self.remember(path)
            self.background(request, lambda: self.scan(roots, data))
            return PENDING
        elif op == "search":
            search=hub_models.abliterated_search if data.get("abliterated") else hub_models.search
            self.background(request, lambda: search(data["term"]))
            return PENDING
        elif op == "list":
            folder = self.download_folder(data)
            def listing():
                rows = hub_models.listing(data["repo"], data["context"],data.get("revision","main"),data.get("file"))
                results = []
                available = pc.available()
                for variant, info in rows:
                    key = variant.parts[0].url
                    self.variants[key] = (data["repo"],variant)
                    target=hub_models.studio_folder(data["repo"],variant,folder)
                    local = bool(hub_models.existing_files(variant, target))
                    results.append(dict(info, key=key, available=available, local=local))
                return results
            self.background(request, listing)
            return PENDING
        elif op == "localVariant":
            repo,variant = self.variants[data["key"]]
            target=hub_models.studio_folder(repo,variant,self.download_folder(data))
            paths = hub_models.existing_files(variant, target)
            if paths:
                import portable
                try:
                    return dict(folder=str(paths[0].parent),required=pc.admission(portable.metadata(paths[0]),data["context"]), available=pc.available())
                except (OSError,ValueError):
                    pass
            if len(variant.parts)>1:
                target = target / (Path(variant.name).stem + ".parts")
            return dict(folder=str(target))
        elif op == "download":
            if self.transfer and self.transfer.is_alive():
                raise ValueError("Another download is in progress.")
            self.cancel_download.clear()
            folder = self.download_folder(data)
            previous = self.destination
            def progress(done, total):
                self.events.put(("progressBytes", [done,total]))
            def download():
                if "key" in data:
                    repo,variant=self.variants[data["key"]]
                    target=model_storage.destination(hub_models.studio_folder(repo,variant,folder))
                    path = hub_models.fetch(variant, target, self.cancel_download, progress)
                else:
                    path = model_fetch.download(data["url"], folder, data["digest"], self.cancel_download, progress)
                self.remember(path.parent)
                rows = self.scan([path], data)
                if data.get("makeDefault") is True and folder != previous:
                    # Serialize preference changes with Settings on the main thread.
                    self.events.put(("downloadDefault", (previous, folder)))
                return rows
            self.background(request, download, True)
            return PENDING
        elif op == "cancelDownload":
            self.cancel_download.set()
        elif op == "open":
            self.current_model=None
            entry = self.entries[data["path"]]
            self.jobs.put(("open", (entry.path, data["context"], data["power"], entry, data["device"],
                                       data.get("backend",self.settings["backend"]))))
        elif op == "ask":
            self.active = data["id"]
            self.stop.clear()
            options=dict(self.web_options,profile=model_controls.profile(self.saved_profiles.get(self.current_model,{})),mode=data.get("mode","local"),
                         key=self.web_keys.get(self.web_options["provider"]))
            if self.images and data.get('media'):
                opts=dict(data['media'],generator=self.settings['media'].get('generator','flux'))
                task=self.images.plan(data["question"],options['mode'],opts)
                if task:
                    if data['prompt']!=data['question']:raise ValueError('Remove the text attachment for image tasks.')
                    self.media_busy=True
                    self.jobs.put(('media',(task,data['question'],opts,options,self.histories.get(self.active,[]))))
                    return
            self.jobs.put(("ask", (data["prompt"], data["thinking"], self.histories.get(self.active, []),
                                  data.get("question",data["prompt"]),options)))
        elif op == "forget":
            self.histories.pop(data["id"], None)
            self.source_urls={k:v for k,v in self.source_urls.items() if not k.startswith(str(data["id"])+"/")}
        elif op == "stop":
            self.stop.set()
        elif op in ("unload","doctor","assess","check"):
            self.stop.clear()
            if op=="unload":self.current_model=None
            self.jobs.put((op, self.settings["backend"] if op=="doctor" else None))
        elif op == "copy":
            if os.name=="nt":
                QApplication.clipboard().setText(data["text"])
                return
            board = ns.NSPasteboard.generalPasteboard()
            board.clearContents()
            board.setString_forType_(data["text"], ns.NSPasteboardTypeString)
        else:
            raise ValueError("Unknown application action.")

    def drain(self):
        messages = []
        while not self.events.empty():
            op, value = self.events.get_nowait()
            if op == "moveEnded":
                self.moving = False
                continue
            if op == "moveFinished":
                moved, errors = value
                profiles = self.saved_profiles.copy()
                for old, new in moved.items():
                    self.entries.pop(old, None)
                    if old in profiles:
                        profiles[new] = profiles.pop(old)
                if profiles != self.saved_profiles:
                    self.saved_profiles = profiles
                    try:
                        save_json(self.profiles, profiles)
                    except OSError as error:
                        errors.append(f"Could not save model settings: {error}")
                continue
            if op == "downloadDefault":
                previous, folder = value
                # A later change in Settings takes precedence over a long transfer.
                if self.destination == previous:
                    try:
                        self.save_preferences({}, model_storage.destination(folder))
                        messages.append(["defaultFolder", str(self.destination)])
                    except (OSError, ValueError) as error:
                        messages.append(["notice", f"Could not save the default folder: {error}"])
                continue
            if op in ('done','cancel','error','overflow'):self.media_busy=False
            if op == "turns":
                self.histories[self.active], value = value
            elif op in ("sources","gallery"):
                import uuid
                for doc in value:
                    if not doc.get("url"):continue
                    ref=str(self.active)+"/"+uuid.uuid4().hex
                    self.source_urls[ref]=doc["url"]
                    doc["sourceId" if op=="gallery" else "id"]=ref
            elif op == "path":
                self.current_model=value=str(value)
                messages.append(["customProfile",value in self.saved_profiles])
            elif op=="mediaUnloaded":self.current_model=None
            if op == "text" and messages and messages[-1][0] == op:
                messages[-1][1] += value
            else:
                messages.append([op, value])
        return messages

    def close(self):
        if not self.closing:
            self.closing = True
            self.stop.set()
            self.cancel_download.set()
            self.jobs.put(("quit", None))


PENDING = object()


if os.name != "nt":
    class Host(ns.NSObject, protocols=[objc.protocolNamed("WKScriptMessageHandler")]):
        def userContentController_didReceiveScriptMessage_(self, controller, msg):
            if not msg.frameInfo().isMainFrame() or self.studio.closing:
                return
            url = msg.frameInfo().request().URL()
            if not url or not url.isFileURL() or Path(url.path()).resolve() != UI / "index.html":
                return
            request, op, data = json.loads(msg.body())
            try:
                value = self.studio.dispatch(op, data, request)
                if value is not PENDING:
                    self.studio.events.put(("result", [request, value, None]))
            except Exception as exc:
                self.studio.events.put(("result", [request, None, str(exc)[:500]]))

        def poll_(self, timer):
            if self.studio.closing:
                if self.studio.moving:
                    self.studio.drain()
                if not self.studio.worker.is_alive() and not (self.studio.transfer and self.studio.transfer.is_alive()):
                    timer.invalidate()
                    ns.NSApp.replyToApplicationShouldTerminate_(True)
                return
            items = self.studio.drain()
            if items:
                self.view.evaluateJavaScript_completionHandler_("receive(" + json.dumps(items) + ")", None)

        def applicationShouldTerminate_(self, sender):
            self.studio.close()
            self.window.orderOut_(None)
            self.studio.worker.join(timeout=0.15)
            if not self.studio.worker.is_alive() and not (self.studio.transfer and self.studio.transfer.is_alive()):
                if self.studio.moving:
                    self.studio.drain()
                return ns.NSTerminateNow
            return ns.NSTerminateLater

        def applicationShouldTerminateAfterLastWindowClosed_(self, sender):
            return True


    def run(state, engine_loop):
        app = ns.NSApplication.sharedApplication()
        app.setActivationPolicy_(ns.NSApplicationActivationPolicyRegular)
        host = Host.alloc().init()
        app.setDelegate_(host)
        menu = ns.NSMenu.new()
        for label, actions in [
            ("LLMario", [("Quit LLMario", "terminate:", "q")]),
            ("Edit", [("Undo","undo:","z"),("Cut","cut:","x"),("Copy","copy:","c"),
                      ("Paste","paste:","v"),("Select all","selectAll:","a")]),
            ("Window", [("Minimize","performMiniaturize:","m"),("Close","performClose:","w")])
        ]:
            item = menu.addItemWithTitle_action_keyEquivalent_(label, None, "")
            sub = ns.NSMenu.alloc().initWithTitle_(label)
            for title, action, key in actions:
                sub.addItemWithTitle_action_keyEquivalent_(title, action, key)
            item.setSubmenu_(sub)
        app.setMainMenu_(menu)
        rect = ns.NSMakeRect(0, 0, 1180, 760)
        mask = ns.NSWindowStyleMaskTitled | ns.NSWindowStyleMaskClosable | ns.NSWindowStyleMaskMiniaturizable | ns.NSWindowStyleMaskResizable
        window = host.window = ns.NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(rect, mask, ns.NSBackingStoreBuffered, False)
        window.setReleasedWhenClosed_(False)
        window.setTitle_(APP_NAME)
        window.setMinSize_((820, 550))
        config = WebKit.WKWebViewConfiguration.new()
        config.userContentController().addScriptMessageHandler_name_(host, "studio")
        view = host.view = WebKit.WKWebView.alloc().initWithFrame_configuration_(rect, config)
        view.setAllowsLinkPreview_(False)
        window.setContentView_(view)
        window.center()
        host.studio = Studio(state, engine_loop)
        timer = ns.NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(0.032, host, "poll:", None, True)
        # Quit runs a nested modal loop until the worker exits.
        ns.NSRunLoop.currentRunLoop().addTimer_forMode_(timer, ns.NSModalPanelRunLoopMode)
        view.loadFileURL_allowingReadAccessToURL_(ns.NSURL.fileURLWithPath_(str(UI / "index.html")), ns.NSURL.fileURLWithPath_(str(UI)))
        window.makeKeyAndOrderFront_(None)
        app.activateIgnoringOtherApps_(True)
        app.run()
