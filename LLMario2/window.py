"""LLMario single-user desktop window."""
import os,sys,queue,threading,json,time
from pathlib import Path
import tkinter as tk
from tkinter import ttk,filedialog,messagebox
import desktop, picker, suitability, library
from chat_ui import ChatLayout

def state_path():
    if sys.platform=="win32" and getattr(sys,"frozen",False):
        return Path(os.environ["LOCALAPPDATA"])/"LLMario2"/"Beta 1"
    if getattr(sys,"frozen",False):
        # Keep the standalone Beta 1 settings and library across upgrades.
        app=Path(sys.executable).resolve()
        shared=Path.home()/"Library/Application Support/LLMario2/Beta 1"
        if (app.parents[1]/"Resources"/"standalone.flag").is_file():return shared
        # The ZIP edition saves beside the app. macOS opens a downloaded app from
        # a read-only copy, where that is impossible, so use the shared folder.
        # Keep using it if the app is moved later, or its settings seem lost.
        beside=app.parents[3]/"LLMario Data"
        if beside.exists():return beside if os.access(beside,os.W_OK) else shared
        return shared if shared.is_dir() or not os.access(beside.parent,os.W_OK) else beside
    return desktop.pc.ROOT/"home/desktop"

def session_label(model,plan,mode):
    qwen_batch = f" · Qwen4 batch {plan['prompt_batch']}" if plan.get("qwen4_metal") else ""
    path=Path(model["path"])
    title=library.variant_title(path,path.name[:34])
    route=plan["route"]
    if plan.get("gpu_layers"):
        route=f'{plan["device_name"]} · {plan["gpu_layers"]} GPU layers'
    return f'{title}  ·  {plan.get("engine","LLMario2 Native")}  ·  {route}{" fallback" if plan["fallback"] else ""}  ·  {plan["context"]:,} tokens  ·  {plan.get("profile",mode)}  ·  KV {plan.get("kv","default")}{desktop.tuning.status(plan)}{qwen_batch}'

def wait_for_memory(minimum,stop,seconds=6):
    # macOS may report the old worker's resident pages briefly after exit.
    deadline=time.monotonic()+seconds
    while desktop.pc.available()<minimum:
        if time.monotonic()>=deadline or stop.wait(.25):return False
    return True


class ReplyStats:
    path=True
    def __init__(self,original):
        self.limited=False
        self.reasoned=False
        self.original=original
        self.text=""
    def observe(self,prompt,cached,count,first,elapsed,finish):
        if self.original:self.original.observe(prompt,cached,count,first,elapsed,finish)
        if count and first is not None:
            if self.reasoned and elapsed>0:
                self.text=f"{count:,} tokens including thinking  ·  {count/elapsed:.1f} tokens/s overall  ·  {first:.2f}s to first text"
                return
            rate=(count-1)/(elapsed-first) if elapsed>first else 0
            self.text=f"{count:,} tokens  ·  {rate:.1f} tokens/s  ·  {first:.2f}s to first text"


class Chat(ChatLayout):
    def __init__(self,root):
        self.root=root
        root.title("LLMario   •   Local chat")
        root.geometry("1060x730")
        root.minsize(820,535)
        root.configure(bg="#f2f4f7")
        self.jobs=queue.Queue()
        self.events=queue.Queue()
        self.stop=threading.Event()
        self.closing=False
        self.ready=False
        self.document=None
        self.test=None
        import readiness
        self.test_prompt=readiness.digit_prompt("5")
        self.output=""
        self.build(state_path())
        self.controls(False)
        root.protocol("WM_DELETE_WINDOW",self.close)
        self.worker=threading.Thread(target=self.loop,daemon=False)
        self.worker.start()
        root.after(40,self.drain)
    def enter(self,event):
        if event.state&1:return
        if self.send.instate(["!disabled"]):self.submit()
        return "break"
    def discover(self,download=False):
        if self.busy:return
        self.picker=picker.Picker(self.root,int(self.context.get()),self.power.get(),self.load,state_path()/"models",download)
        if not download:self.picker.saved.invoke()

    def selected_engine(self):
        return ("native","llamacpp")[self.backend.current()]
    def inspect(self):
        self.controls(True)
        self.status.set("Checking the local worker and storage…")
        self.jobs.put(("doctor",self.selected_engine()))

    def controls(self,busy,answer=False):
        self.thinking.configure(state="readonly" if self.ready and not busy else "disabled")
        self.download.configure(state="disabled" if busy else "normal")
        self.find.configure(state="disabled" if busy else "normal")
        self.doctor.configure(state="disabled" if busy else "normal")
        for button in (self.send,self.attach,self.clear,self.check,self.answers):
            button.configure(state="normal" if self.ready and not busy else "disabled")
        self.choose.configure(state="disabled" if busy else "normal")
        self.cancel.configure(state="normal" if answer else "disabled")
        self.display(busy,answer)
    def add(self,text,tag="body"):
        self.welcome.place_forget()
        self.lines.append((text,tag))
        self.transcript.configure(state="normal")
        self.transcript.insert("end",text,tag)
        self.transcript.see("end")
        self.transcript.configure(state="disabled")
    def reset(self):
        if self.busy:return
        self.save_current()
        self.blank()
        self.refresh_chats()
        self.controls(False)
        if self.ready:
            self.status.set("Ready")
            self.entry.focus_set()

    def blank(self):
        self.entry.configure(state="normal")
        self.active=None
        self.lines=[]
        self.turns=[]
        self.output=""
        self.stats.set("Send a message to see reply speed.")
        self.transcript.configure(state="normal")
        self.transcript.delete("1.0","end")
        self.transcript.configure(state="disabled")
        self.entry.delete("1.0","end")
        self.entry.edit_reset()
        self.document=None
        self.attach.configure(text="Attach…")
    def pick(self):
        path=filedialog.askopenfilename(filetypes=[("GGUF","*.gguf")])
        if path:self.load(Path(path))
    def load(self,path,entry=None):
        self.reset()
        self.open_worker(path,entry)

    def open_worker(self,path,entry=None):
        self.current=path
        self.model_menu()
        self.thinking.set("auto")
        self.ready=False
        self.controls(True)
        self.status.set("Loading model…")
        self.jobs.put(("open",(path,int(self.context.get()),self.power.get(),entry,self.device.get(),self.selected_engine())))
    def assess(self):
        if not messagebox.askokcancel("Test this model", "Run six built-in prompts on this device? This can take several minutes. Your conversation stays separate."):
            return
        self.stop.clear()
        self.controls(True,True)
        self.jobs.put(("assess",None))

    def check_cache(self):
        if not messagebox.askokcancel("Check cache precision","Run 12 local test requests and reload this model? This may take several minutes. The test uses built-in prompts and keeps your chat in memory. Use auto or eco."):
            return
        self.stop.clear()
        self.ready=False
        self.controls(True,True)
        self.status.set("Checking cache formats…")
        self.jobs.put(("check",None))
    def file(self):
        if self.document:
            self.document=None
            self.attach.configure(text="Attach…")
            return
        path=filedialog.askopenfilename(filetypes=[("Text","*.txt *.md *.csv")])
        if not path:return
        try:
            p=Path(path)
            with p.open("rb") as stream:data=stream.read(131073)
            if len(data)>131072:raise ValueError("Choose a shorter document (128 KiB maximum).")
            self.document=(p.name,data.decode("utf-8"))
            self.attach.configure(text="Remove "+p.name[:28])
        except (OSError,ValueError) as e:self.status.set(str(e)[:90])
    def submit(self):
        prompt=self.entry.get("1.0","end").strip()
        if not prompt:return
        self.entry.delete("1.0","end")
        self.entry.edit_reset()
        self.pending=(prompt,self.document)
        self.begin_turn(prompt)
        if self.document:
            name,text=self.document
            self.add("Attached "+name+"\n")
            self.file()
            question=text+"\n\n"+prompt
        else:question=prompt
        self.add("  "+prompt+"  ","user")
        self.add("\n")
        self.add("LLMario\n","speaker")
        self.stop.clear()
        self.controls(True,True)
        self.output=""
        self.status.set("Generating…")
        self.tick()
        self.jobs.put(("ask",(question,self.thinking.get(),self.turns)))
    def loop(self):
        from contextlib import ExitStack
        state = getattr(self, "state", None) or state_path()
        with ExitStack() as stack:
            while True:
                op,value=self.jobs.get()
                if op=="quit":return
                try:
                    if op=="assess":
                        try:
                            result=suitability.probe(endpoint,self.stop,lambda i:self.events.put(("progress",f"Answer check {i} of 6")))
                            note=suitability.guidance(result)
                        except desktop.Cancelled:
                            note="Answer check stopped."
                        except Exception as exc:
                            note="Answer check unavailable. "+str(exc)[:160]
                        self.events.put(("assessed",note))
                        continue
                    if op=="doctor":
                        import readiness
                        info=readiness.inspect(state,engine=value or "native")
                        self.events.put(("setup", info))
                        continue
                    if op=="media":
                        import web_research
                        task,question,opts,options,history=value
                        def emit(event,payload):
                            self.events.put((event,payload))
                        # Keep the optimized session hot when headroom permits.
                        need=10 if opts.get("quality")=="Detailed" else 7
                        if task in ('create','combine') and opts.get('generator')=='zimage':
                            need=14 if opts.get('quality')=='Detailed' else 11
                        if task in ("vision","find"):need=4
                        if task=="cutout":need=2
                        release=False
                        def ensure_room(gib):
                            nonlocal release,endpoint
                            if desktop.pc.available()>=gib*2**30:return
                            emit("webProgress","Freeing memory for the image task…")
                            stack.close()
                            endpoint=None
                            release=True
                            if not wait_for_memory(gib*2**30,self.stop):
                                if self.stop.is_set():raise desktop.Cancelled()
                                raise ValueError("Not enough memory. Close other apps or use Fast quality.")
                        try:
                            # Combined tasks need the live chat endpoint to write the brief.
                            # Defer releasing its weights until the brief is complete.
                            if task=='combine':
                                if not wait_for_memory(4*2**30,self.stop):
                                    if self.stop.is_set():raise desktop.Cancelled()
                                    raise ValueError("Free memory for vision or load a smaller chat model to compare photos.")
                                answer,stats=self.images.run(task,question,opts,options,endpoint,self.stop,emit,
                                    before_render=lambda:ensure_room(need))
                            else:
                                ensure_room(need)
                                answer,stats=self.images.run(task,question,opts,options,endpoint,self.stop,emit)
                        except web_research.Stopped:
                            raise desktop.Cancelled()
                        finally:
                            if release and not self.closing:
                                emit("webProgress","Restoring the chat model…")
                                try:
                                    wait_for_memory(desktop.pc.admission(model,plan['context']),self.stop)
                                    endpoint,model,plan,mode,reuse=stack.enter_context(desktop.session(args,state))
                                    emit("mediaRestored",session_label(model,plan,mode))
                                except Exception as exc:
                                    # Keep any finished image, or the original image error.
                                    emit("mediaUnloaded","Reload the chat model to continue. "+str(exc)[:160])
                        emit("turns",(history+[dict(role="user",content=question),dict(role="assistant",content=answer)],stats))
                        emit("done","")
                        continue
                    if op=="unload":stack.close();continue
                    if op in ("open","check"):
                        stack.close()
                        if op=="open":
                            args=desktop.arguments().parse_args([])
                            args.model,args.context,args.power,args.entry,args.device=value[:5]
                            if len(value)>5:args.backend=value[5]
                            if args.device=="cpu-mmap":
                                args.device="cpu"
                                args.low_memory=True
                        else:
                            args.model=Path(model["path"])
                            try:
                                result=desktop.kv.qualify(args,state,self.stop,lambda i:self.events.put(("progress",f"Cache test {i} of 12")))
                                note="Cache check passed." if result["passed"] else "Cache check failed. Using default precision."
                            except desktop.Cancelled:note="Cache check cancelled."
                            except Exception as exc:note=f"Cache check unavailable. {str(exc)[:150]}"
                            self.events.put(("notice",note))
                            if self.closing:return
                        endpoint,model,plan,mode,reuse=stack.enter_context(desktop.session(args,state))
                        self.events.put(("thinking",endpoint.controls))
                        self.events.put(("path",Path(model["path"])))
                        self.events.put(("ready",session_label(model,plan,mode)))
                    else:
                        question,preference,history=value[:3]
                        prompt=question
                        original=history
                        # The model test and KV checks continue to use Auto.
                        profile=value[4].get("profile",{}) if len(value)==5 else {}
                        native=profile.get("chat")=="native"
                        endpoint.thinking="default" if native else preference
                        if not native and profile.get("instructions"):
                            history=[dict(role="system",content=profile["instructions"]),*history]
                        stats=ReplyStats(endpoint.meter)
                        endpoint.meter=stats
                        try:
                            if len(value)==5 and value[4]["mode"]!="local":
                                import web_research
                                try:
                                    history,prompt=web_research.prepare(endpoint,history,question,value[3],value[4],
                                        self.state,self.stop,lambda event,payload:self.events.put((event,payload)))
                                except web_research.Stopped:
                                    raise desktop.Cancelled()
                            if self.stop.is_set():raise desktop.Cancelled()
                            history=desktop.reply(endpoint,history,prompt,model_defaults=native,
                                temperature=profile.get("temperature"),limit=profile.get("limit"),emit=lambda s:self.events.put(("text",s)),cancel=self.stop)
                        finally:
                            endpoint.thinking="auto"
                            endpoint.meter=stats.original
                            if stats.limited:stats.text+=" · Token limit reached"
                        history=original+[dict(role="user",content=question),history[-1]]
                        self.events.put(("turns",(history,stats.text)))
                        self.events.put(("done",""))
                except desktop.dialog.PromptTooLong as exc:self.events.put(("overflow",str(exc)))
                except desktop.Cancelled:self.events.put(("cancel","Stopped."))
                except Exception as e:self.events.put(("error",str(e)[:280]))
    def drain(self):
        parts=[]
        def flush():
            if parts:
                text="".join(parts)
                self.output+=text
                self.add(text)
                parts.clear()
        while not self.events.empty():
            op,value=self.events.get()
            if op=="text":
                parts.append(value)
                continue
            flush()
            if op=="library":
                self.install_menu(value)
                continue
            if op=="path":
                self.current=value
                if value not in self.model_paths.values():
                    key=value.name
                    while key in self.model_paths:key+=" ·"
                    self.model_paths[key]=value
                self.model_menu()
                continue
            if op=="turns":
                self.turns,stats=value
                self.stats.set(stats)
                continue
            if op=="setup":
                hw=value["hardware"]
                choices=["auto"]+(["cpu"] if hw["cpu_control"] else [])
                if hw["device_control"]:
                    choices.extend(x["id"] for x in hw["devices"])
                self.device.configure(values=choices)
                if self.device.get() not in choices:self.device.set("auto")
                summary=", ".join(x["id"]+" "+x["name"] for x in hw["devices"]) or hw["status"]
                self.status.set(f'{value["system"]} {value["cpu"]} · worker responds · {summary} · {value["available_MiB"]/1024:.1f} GiB available · {value["source"]}')
                self.controls(False)
                continue
            if op=="assessed":
                self.add("\n"+value+"\n")
                self.status.set("Ready")
                self.controls(False)
                continue
            if op=="progress":
                self.status.set(value)
                continue
            if op=="notice":
                self.add("\n"+value+"\n")
                self.status.set("Reopening model…")
                continue
            if op=="overflow":
                prompt,document=self.pending
                self.add("\n"+value+"\n")
                if not self.entry.get("1.0","end").strip():
                    self.entry.insert("1.0",prompt)
                    self.document=document
                    if document:self.attach.configure(text="Remove "+document[0][:28])
                self.status.set("Prompt too long. Your previous conversation is still available.")
                self.entry.focus_set()
            if op in ("done","cancel","overflow","error"):self.pending=None
            if op=="overflow":
                self.controls(False)
                continue
            if op=="thinking":
                choices=("auto","on","default") if value.get("toggle") or value.get("effort") else ("auto","default")
                self.thinking.configure(values=choices)
                if self.thinking.get() not in choices:self.thinking.set("auto")
                continue
            if op=="ready":
                self.ready=True
                self.label=value
                self.summary.set(value)
                self.controls(False)
                self.status.set("Ready")
                self.entry.focus_set()
                if self.test is not None:
                    self.entry.insert("1.0",self.test_prompt)
                    self.submit()
                continue
            elif op=="done":
                self.add("\n")
                if self.stats.get():self.add(self.stats.get()+"\n","meta")
                self.status.set("Ready")
            else:
                self.add("\n"+value+"\n")
                self.status.set("Open another model or start a new chat.")
            self.controls(False)
            if self.test is not None:
                import fast_header
                self.test.write_text(json.dumps({"native_header":bool(fast_header.reader()),"state":op,"text":self.output,"error":value}))
                self.close()
        flush()
        if self.closing and not self.worker.is_alive():self.root.destroy()
        else:self.root.after(16 if self.cancel.instate(["!disabled"]) else 45,self.drain)
    def close(self):
        if self.closing:return
        self.closing=True
        self.root.withdraw()
        self.stop.set()
        self.jobs.put(("quit",None))

if __name__=="__main__":
    if sys.argv[1:2]==["--cli"]:
        desktop.main(state_path(),sys.argv[2:])
        raise SystemExit(0)
    if sys.platform == "win32" and getattr(sys,"frozen",False) and (len(sys.argv)==1 or sys.argv[1]=="--studio-test"):
        import windows_studio
        raise SystemExit(windows_studio.run(state_path(),Chat.loop))
    if sys.platform == "darwin" and len(sys.argv) == 1:
        try:
            import studio_host
        except ModuleNotFoundError as exc:
            if getattr(sys, "frozen", False) or exc.name not in ("WebKit", "AppKit", "objc"):
                raise
        else:
            studio_host.run(state_path(), Chat.loop)
            raise SystemExit(0)
    root=tk.Tk()
    app=Chat(root)
    if len(sys.argv) in (4,5) and sys.argv[1]=="--smoke":
        root.withdraw()
        app.test=Path(sys.argv[3])
        if len(sys.argv)==5:app.test_prompt=sys.argv[4]
        app.load(Path(sys.argv[2]))
    elif any((state_path()/f).exists() for f in ("selection.json","portable.json")):app.load(None)
    root.mainloop()
