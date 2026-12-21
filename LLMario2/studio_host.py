"""macOS desktop host. The existing worker loop owns all engine sessions and turns."""
import json
import os
from pathlib import Path
import model_controls
import queue
import tempfile
import threading

import AppKit as ns
import WebKit
import objc
import hub_models
import library
import model_fetch
import model_storage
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
        self.current_model = None
        self.profiles = state / "model-controls.json"
        self.saved_profiles = read_json(self.profiles, {})
        self.destination = model_storage.initial(self.settings.get("folder"), state / "models")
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

    def remember(self, folder):
        folders = read_json(self.folders, [])
        save_json(self.folders, list(dict.fromkeys([str(folder), *folders]))[:24])

    def scan(self, roots, args):
        roots = [Path(p) for p in roots if Path(p).exists()]
        mapped = args.get("device")=="cpu-mmap" and args.get("backend","llamacpp")=="llamacpp"
        entries = library.scan(roots, args["context"], args["power"], recursive=True, mapped_cpu=mapped)[1] if roots else []
        if args.get("backend") == "vortex":
            import vortex_worker
            for entry in entries:
                if entry.model and entry.model["architecture"] not in vortex_worker.ARCHITECTURES:
                    entry.context = 0
                    entry.status = "Unsupported"
                    entry.detail = "Vortex cannot load this architecture. Choose llama.cpp in Settings."
        self.entries.update({str(e.path): e for e in entries})
        return [dict(e.summary(), path=str(e.path), title=e.title,
                     size=(e.model or {}).get("size_bytes", 0)) for e in entries]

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
        if op == "init":
            memory = pc.available()
            rows = read_json(UI / "models.json", [])
            for row in rows:
                row["minimum"] = (pc.runtime_bytes(row["approxBytes"]) * 5 + 3) // 4
            return dict(models=rows, folder=str(self.destination), memory=memory, web=self.web_options,
                        settings=self.settings, worker=str(pc.WORKER))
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
            ns.NSWorkspace.sharedWorkspace().activateFileViewerSelectingURLs_([ns.NSURL.fileURLWithPath_(str(path))])
            return
        if op == "settings":
            engine=data.get("backend","llamacpp")
            if engine not in ("llamacpp","vortex"):
                raise ValueError("Unknown inference backend.")
            self.settings["backend"]=engine
            self.settings.update({k:data[k] for k in ("power","context","device","thinking")})
            save_json(self.prefs, self.settings)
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
                import objc
                with objc.autorelease_pool():
                    if not ns.NSWorkspace.sharedWorkspace().openURL_(ns.NSURL.URLWithString_(url)):
                        raise ValueError("Could not open the browser.")
            self.background(request,launch)
            return PENDING
        elif op == "folder":
            path = choose("folder", self.destination)
            if path:
                self.destination = model_storage.destination(path)
                self.settings["folder"] = str(self.destination)
                save_json(self.prefs, self.settings)
            return str(self.destination)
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
            def listing():
                rows = hub_models.listing(data["repo"], data["context"],data.get("revision","main"),data.get("file"))
                results = []
                available = pc.available()
                for variant, info in rows:
                    key = variant.parts[0].url
                    self.variants[key] = (data["repo"],variant)
                    target=hub_models.studio_folder(data["repo"],variant,self.destination)
                    local = bool(hub_models.existing_files(variant, target))
                    results.append(dict(info, key=key, available=available, local=local))
                return results
            self.background(request, listing)
            return PENDING
        elif op == "localVariant":
            repo,variant = self.variants[data["key"]]
            target=hub_models.studio_folder(repo,variant,self.destination)
            paths = hub_models.existing_files(variant, target)
            if paths:
                import portable
                try:
                    return dict(folder=str(target),required=pc.admission(portable.metadata(paths[0]),data["context"]), available=pc.available())
                except (OSError,ValueError):
                    pass
            return dict(folder=str(target))
        elif op == "download":
            if self.transfer and self.transfer.is_alive():
                raise ValueError("Another download is in progress.")
            self.cancel_download.clear()
            folder = model_storage.destination(self.destination)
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
                return self.scan([path], data)
            self.background(request, download, True)
            return PENDING
        elif op == "cancelDownload":
            self.cancel_download.set()
        elif op == "open":
            self.current_model=None
            entry = self.entries[data["path"]]
            self.jobs.put(("open", (entry.path, data["context"], data["power"], entry, data["device"],
                                       data.get("backend",self.settings.get("backend","llamacpp")))))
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
            self.jobs.put((op, None))
        elif op == "copy":
            board = ns.NSPasteboard.generalPasteboard()
            board.clearContents()
            board.setString_forType_(data["text"], ns.NSPasteboardTypeString)
        else:
            raise ValueError("Unknown application action.")

    def drain(self):
        messages = []
        while not self.events.empty():
            op, value = self.events.get_nowait()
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
    window.setTitle_("LLMario2 Beta 1")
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
