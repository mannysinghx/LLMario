"""A local model chooser. All file inspection runs off the Tk event loop."""
from pathlib import Path
import json
import os
import tempfile
import queue
import threading
import tkinter as tk
from tkinter import filedialog, ttk
import model_storage
import library, model_fetch, hub_models, hub_panel


class Picker:
    def __init__(self, parent, context, policy, on_open, downloads=None, download=False):
        self.downloads=downloads or library.pc.ROOT/"home/desktop/models"
        self.catalog=self.downloads.parent/"model-folders.json"
        try:
            with self.catalog.open(encoding="utf8") as stream:
                folders=json.loads(stream.read(65536))
            self.folders=[f for f in folders if isinstance(f,str) and Path(f).is_absolute()][:24] if isinstance(folders,list) else []
        except (OSError,ValueError):
            self.folders=[]
        self.busy=False
        self.closing=False
        self.context, self.policy, self.on_open = context, policy, on_open
        self.stop = threading.Event()
        self.queue = queue.Queue()
        self.entries = []
        self.win = win = tk.Toplevel(parent)
        win.title("LLMario • Models")
        win.geometry("900x720")
        win.minsize(790,650)
        win.protocol("WM_DELETE_WINDOW",self.close)
        win.bind("<Escape>",lambda _:self.close())
        win.grab_set()
        outer=ttk.Frame(win,padding=16)
        outer.pack(fill="both",expand=True)
        ttk.Label(outer,text="Model library",font=("Helvetica",19,"bold")).pack(anchor="w")
        ttk.Label(outer,text=f"{context:,} requested tokens   ·   {policy}   ·   Open a trusted GGUF chat model").pack(anchor="w",pady=(3,10))
        self.tabs=ttk.Notebook(outer)
        self.tabs.pack(fill="both",expand=True)
        self.local=frame=ttk.Frame(self.tabs,padding=12)
        self.remote=ttk.Frame(self.tabs,padding=16)
        self.tabs.add(frame,text="On this computer")
        self.build_download()
        self.hub=hub_panel.Browser(self)
        self.tabs.add(self.remote,text="Direct download")
        top=ttk.Frame(frame)
        top.pack(fill="x")
        self.path=tk.StringVar()
        ttk.Label(top,text="File or folder").pack(side="left")
        self.input=ttk.Combobox(top,textvariable=self.path,values=self.folders)
        self.input.pack(side="left",fill="x",expand=True,padx=6)
        self.input.bind("<Return>",lambda _:self.from_path())
        self.input.bind("<<ComboboxSelected>>",lambda _:self.from_path())
        self.pin=ttk.Button(top,text="Save folder",command=self.pin_folder)
        self.pin.pack(side="right",padx=(5,0))
        self.search=ttk.Button(top,text="Search path",command=self.from_path)
        self.search.pack(side="right")
        tools=ttk.Frame(frame)
        tools.pack(fill="x",pady=(6,0))
        self.browse=ttk.Button(tools,text="Browse folder…",command=self.pick)
        self.browse.pack(side="left")
        self.common=ttk.Button(tools,text="Search this computer",command=lambda:self.scan(None))
        self.common.pack(side="left",padx=5)
        self.saved=ttk.Button(tools,text="My models",command=lambda:self.scan([self.downloads,*map(Path,self.folders)]))
        self.saved.pack(side="left")
        self.deep=tk.BooleanVar(value=True)
        ttk.Checkbutton(tools,text="Subfolders",variable=self.deep).pack(side="right")
        self.status=tk.StringVar(value="Search common locations or select a folder on any mounted disk.")
        ttk.Label(outer,textvariable=self.status,wraplength=730).pack(anchor="w",pady=(8,0))
        self.bar=ttk.Progressbar(outer,mode="determinate")
        self.bar.pack(fill="x",pady=6)
        filters=ttk.Frame(frame)
        filters.pack(fill="x",pady=(10,0))
        ttk.Label(filters,text="Filter models").pack(side="left")
        self.filter=tk.StringVar()
        ttk.Entry(filters,textvariable=self.filter).pack(side="left",fill="x",expand=True,padx=6)
        self.filter.trace_add("write",self.filter_rows)
        self.fits=tk.BooleanVar(value=False)
        ttk.Checkbutton(filters,text="Fits this context",variable=self.fits,command=self.filter_rows).pack(side="right")
        panel = ttk.Frame(frame)
        panel.pack(fill="both",expand=True,pady=12)
        columns = ("File","Est. RAM","Tokens","Profile","Fit")
        self.table = tree = ttk.Treeview(panel,columns=columns,show="headings",selectmode="browse",height=6)
        for name,width in zip(columns,(248,90,84,100,92)):
            tree.heading(name,text=name,anchor="w")
            tree.column(name,width=width,minwidth=68,stretch=name=="File")
        scroll=ttk.Scrollbar(panel,command=tree.yview)
        tree.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right",fill="y")
        tree.pack(fill="both",expand=True)
        tree.bind("<<TreeviewSelect>>",self.select)
        tree.bind("<Double-1>",lambda event:self.open() if tree.identify_row(event.y) else None)
        tree.bind("<Return>",lambda _:self.open())
        self.detail = tk.StringVar(value="The first suggestion prioritizes context, then lower memory usage. Quality and GPU fit can vary.")
        ttk.Label(frame,textvariable=self.detail,wraplength=712,justify="left").pack(anchor="w")
        actions=ttk.Frame(outer)
        actions.pack(fill="x",pady=(10,0))
        self.launch=ttk.Button(actions,text="Open selected",command=self.open,state="disabled",style="Primary.TButton")
        self.launch.pack(side="right")
        ttk.Button(actions,text="Cancel",command=self.close).pack(side="right",padx=6)
        self.buttons=(self.pin,self.browse,self.search,self.common,self.saved,self.fetch,self.destination)
        if download:self.tabs.select(self.hub.frame)
        self.tabs.bind("<<NotebookTabChanged>>",self.tab_changed)
        self.fetch.configure(style="Primary.TButton")
        self.hub.download.configure(style="Primary.TButton")
        self.hub.go.configure(style="Primary.TButton")
        self.tab_changed()
        if download:self.hub.show_popular()

    def tab_changed(self,event=None):
        if self.busy:return
        if self.tabs.select()==str(self.local):self.launch.pack(side="right")
        else:self.launch.pack_forget()
        if self.tabs.select()==str(self.hub.frame):
            self.launch.configure(state="disabled")
            self.status.set(self.hub.message)
            self.hub.input.focus_set()
        elif self.tabs.select()==str(self.remote):
            self.launch.configure(state="disabled")
            self.status.set("Only Download contacts the source. No chat text is sent.")
        else:
            self.status.set(getattr(self,"summary","Search common locations or choose a folder on any mounted disk."))
            self.select()

    def build_download(self):
        frame=self.remote
        frame.columnconfigure(1,weight=1)
        self.source=tk.StringVar(value=next(iter(model_fetch.PRESETS)))
        self.url=tk.StringVar()
        self.digest=tk.StringVar()
        self.folder=tk.StringVar(value=str(model_storage.default(self.downloads)))
        self.menu=ttk.Combobox(frame,textvariable=self.source,state="readonly",
                               values=(*model_fetch.PRESETS,"Custom HTTPS link"))
        self.menu.grid(row=0,column=1,columnspan=2,sticky="ew",pady=5)
        self.menu.bind("<<ComboboxSelected>>",self.preset)
        for i,label in enumerate(("Model","GGUF link","SHA-256","Save to")):
            ttk.Label(frame,text=label).grid(row=i,column=0,sticky="w",padx=(0,10))
        self.link=ttk.Entry(frame,textvariable=self.url)
        self.hash=ttk.Entry(frame,textvariable=self.digest)
        for i,field in enumerate((self.link,self.hash),1):
            field.grid(row=i,column=1,columnspan=2,sticky="ew",pady=6)
        ttk.Entry(frame,textvariable=self.folder).grid(row=3,column=1,sticky="ew")
        self.destination=ttk.Button(frame,text="Choose…",command=self.select_folder)
        self.destination.grid(row=3,column=2,padx=(6,0))
        ttk.Label(frame,wraplength=670,justify="left",text="Presets use public files from bartowski on Hugging Face with a pinned checksum. For other single-file models choose Custom HTTPS link and paste a direct .gguf URL. A SHA-256 checksum is optional for custom links. Check the model license and source before downloading.").grid(row=4,column=0,columnspan=3,sticky="w",pady=18)
        self.fetch=ttk.Button(frame,text="Download",command=self.start_download)
        self.fetch.grid(row=5,column=2,sticky="e")
        self.preset()

    def preset(self,event=None):
        pair=model_fetch.PRESETS.get(self.source.get())
        self.url.set(pair[0] if pair else "")
        self.digest.set(pair[1] if pair else "")
        for widget in (self.link,self.hash):widget.configure(state="readonly" if pair else "normal")
        if not pair:self.link.focus_set()

    def select_folder(self):
        value=filedialog.askdirectory(parent=self.win,mustexist=True)
        if value:self.folder.set(value)

    def start_download(self,variant=None):
        if self.busy:return
        url,folder,digest=self.url.get().strip(),self.folder.get().strip(),self.digest.get().strip()
        if not folder or not Path(folder).expanduser().is_absolute():
            self.status.set("Choose an absolute destination folder.")
            return
        def fetch():
            def update(n,total):
                self.queue.put(("progress",n,total))
            if variant is None:
                path=model_fetch.download(url,model_storage.destination(folder),digest,self.stop,update)
            else:
                path=hub_models.fetch(variant,model_storage.destination(folder),self.stop,update)
            self.queue.put(("saved",path))
            return library.scan(path,self.context,self.policy,self.stop)
        self.start(fetch,"Connecting to the model source…")

    def remember(self,path):
        name=str(path)
        updated=[name]+[v for v in self.folders if v!=name]
        updated=updated[:24]
        self.catalog.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.NamedTemporaryFile("w",encoding="utf8",dir=self.catalog.parent,delete=False) as out:
            json.dump(updated,out,ensure_ascii=False,indent=2)
        try:os.replace(out.name,self.catalog)
        finally:Path(out.name).unlink(missing_ok=True)
        self.folders=updated
        self.input.configure(values=updated)

    def pin_folder(self):
        try:
            value=self.path.get().strip()
            if not value:raise ValueError("Enter a path or choose a folder first.")
            path=Path(value).expanduser().resolve(strict=True)
            self.remember(path if path.is_dir() else path.parent)
            self.status.set("Folder saved. Choose My models to search saved folders and downloads.")
        except (OSError,ValueError,RuntimeError) as error:
            self.status.set(str(error))

    def from_path(self):
        value=self.path.get().strip()
        if len(value)>1 and value[0]==value[-1] and value[0] in (chr(34),chr(39)):value=value[1:-1]
        if value:self.scan(Path(value))
        else:self.status.set("Paste a GGUF file or folder path first.")

    def pick(self):
        folder=filedialog.askdirectory(parent=self.win,mustexist=True)
        if folder:self.scan(Path(folder))

    def scan(self,folder):
        if self.busy:return
        saved=isinstance(folder,list)
        recursive=self.deep.get() or folder is None or saved
        self.path.set(str(folder) if folder and not saved else "")
        def search():
            roots=library.locations(self.downloads) if folder is None else folder
            if saved:roots=[d for d in roots if d.is_dir()]
            return library.scan(roots,self.context,self.policy,self.stop,recursive=recursive,
                                progress=lambda n:self.queue.put(("search",n)))
        self.start(search,"Reading local model headers…")

    def start(self,task,status,callback=None):
        self.busy=True
        self.callback=callback
        self.hub.busy(True)
        for tab in self.tabs.tabs():
            if self.tabs.select()!=tab:self.tabs.tab(tab,state="disabled")
        self.summary=""
        self.just_saved=False
        self.filter.set("")
        self.fits.set(False)
        self.table.delete(*[str(i) for i in range(len(self.entries)) if self.table.exists(str(i))])
        self.entries=[]
        for button in (*self.buttons,self.launch):button.configure(state="disabled")
        self.status.set(status)
        self.bar.configure(value=0)
        self.detail.set("")
        def work():
            try:self.queue.put(("result",task()))
            except Exception as exc:self.queue.put(("error",str(exc)[:240]))
        threading.Thread(target=work,daemon=True).start()
        self.win.after(40,self.finish)

    def finish(self):
        while True:
            try:item=self.queue.get_nowait()
            except queue.Empty:
                self.win.after(50,self.finish)
                return
            if item[0]=="progress":
                _,n,total=item
                suffix=f" of {total/2**20:,.1f} MiB" if total else ""
                self.status.set(f"Downloaded {n/2**20:,.1f} MiB"+suffix)
                if total:self.bar.configure(value=100*n/total)
            elif item[0]=="search":self.status.set(f"Searching folders… {item[1]:,} checked")
            elif item[0]=="saved":
                self.just_saved=True
                self.path.set(str(item[1]))
                self.folder.set(str(item[1].parent))
                if item[1].parent!=self.downloads:
                    try:self.remember(item[1].parent)
                    except OSError:pass
                self.bar.configure(value=100)
            else:break
        if self.closing:
            self.win.destroy()
            return
        self.busy=False
        for tab in self.tabs.tabs():self.tabs.tab(tab,state="normal")
        self.hub.busy(False)
        for button in self.buttons:button.configure(state="normal")
        if item[0]=="error":
            self.status.set(item[1])
            self.bar.configure(value=0)
            return
        if self.callback:
            self.callback(item[1])
            return
        self.tabs.select(self.local)
        result=item[1]
        self.info,self.entries=result
        info=self.info
        if not self.entries:
            self.summary="No GGUF files here. Browse a folder or select Hugging Face to download a model."
            self.status.set(self.summary)
            return
        self.status.set(f'{info["cpu"]} · {info["backend"]} · {info["available_mib"]/1024:.1f} GiB available · {info["power"]}'+(" · Scan limit reached" if info["limited"] else ""))
        self.summary=("Model ready · " if self.just_saved else f"{len(self.entries)} found · ")+self.status.get()
        if info["skipped"]:self.summary+=f' · {info["skipped"]} unavailable'
        self.status.set(self.summary)
        names=[e.title for e in self.entries]
        for i,e in enumerate(self.entries):
            name=e.title if names.count(e.title)==1 else f"{e.title}  ·  {e.path.parent.name}"
            size=f"{e.estimated/2**30:.1f} GiB" if e.estimated else "—"
            self.table.insert("","end",iid=str(i),values=(name,size,f"{e.context:,}" if e.context else "—",e.profile or "—",e.status))
        self.filter_rows()
        self.table.focus_set()

    def filter_rows(self,*_):
        if self.busy or not self.entries:return
        term=self.filter.get().casefold().strip()
        matches=[str(i) for i,e in enumerate(self.entries)
                 if (not self.fits.get() or e.status=="Fits")
                 and term in f"{e.title} {e.path}".casefold()]
        self.table.set_children("",*matches)
        if matches:
            selected=self.table.selection()
            key=selected[0] if selected and selected[0] in matches else matches[0]
            self.table.selection_set(key)
            self.table.focus(key)
            self.select()
        else:
            self.table.selection_remove(*self.table.selection())
            self.launch.configure(state="disabled")
            self.detail.set("No matches. Clear the filter or change the context length.")

    def select(self,event=None):
        selection=self.table.selection()
        if not selection or not self.entries or self.tabs.select()!=str(self.local):return
        e=self.entries[int(selection[0])]
        hint="Suggested for memory fit. " if selection[0]=="0" and e.context else ""
        self.detail.set(str(e.path)+"\n"+(self.info["warning"] or f"{hint}{e.detail}"))
        self.launch.configure(state="normal" if e.context and not self.info["warning"] else "disabled")

    def open(self):
        selection=self.table.selection()
        if not selection or self.launch.instate(["disabled"]):return
        entry=self.entries[int(selection[0])]
        if not entry.context:return
        self.close()
        self.on_open(entry.path,entry)

    def close(self):
        self.stop.set()
        if self.busy:
            self.closing=True
            self.status.set("Cancelling…")
        else:self.win.destroy()
