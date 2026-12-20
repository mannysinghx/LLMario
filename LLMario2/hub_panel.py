"""Hugging Face tab. All network requests run on the picker's worker."""
import tkinter as tk
from tkinter import ttk

import hub_models as hub
import personal as pc


def size(n):
    return f"{n/2**30:,.2f} GiB" if n>=2**30 else f"{n/2**20:,.1f} MiB"


class Browser:
    def __init__(self,owner):
        self.owner=owner
        self.frame=f=ttk.Frame(owner.tabs,padding=12)
        owner.tabs.add(f,text="Hugging Face")
        self.query=tk.StringVar()
        self.repo=tk.StringVar()
        self.note=tk.StringVar(value="Search for public GGUF models, or enter an exact owner/repository below.")
        self.rows=[]
        self.message="Search sends your query to Hugging Face. Viewing files reads repository metadata and a GGUF header."
        top=ttk.Frame(f)
        top.pack(fill="x")
        ttk.Label(top,text="Model name",width=13).pack(side="left")
        self.input=ttk.Entry(top,textvariable=self.query)
        self.input.pack(side="left",expand=True,fill="x")
        self.input.bind("<Return>",lambda _:self.search())
        self.go=ttk.Button(top,text="Search",width=14,command=self.search)
        self.go.pack(side="left",padx=(6,0))
        self.popular=ttk.Button(top,text="Popular",command=self.show_popular)
        self.popular.pack(side="left",padx=(4,0))
        results=ttk.Frame(f)
        results.pack(fill="both",expand=True,pady=(7,0))
        self.results=ttk.Treeview(results,columns=("repo",),show="headings",selectmode="browse",height=4)
        self.results.heading("repo",text="Live repositories  ·  Select a model to view its files",anchor="w")
        scroll=ttk.Scrollbar(results,command=self.results.yview)
        self.results.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right",fill="y")
        self.results.pack(side="left",fill="both",expand=True)
        self.results.bind("<ButtonRelease-1>",self.choose)
        self.results.bind("<Return>",self.choose)
        mid=ttk.Frame(f)
        mid.pack(fill="x",pady=(5,8))
        ttk.Label(mid,text="Repository",width=13).pack(side="left")
        self.repos=ttk.Combobox(mid,textvariable=self.repo,height=14)
        self.repos.pack(side="left",fill="x",expand=True)
        self.repos.bind("<Return>",lambda _:self.files())
        self.repos.bind("<<ComboboxSelected>>",lambda _:self.files())
        self.view=ttk.Button(mid,text="View files",width=14,command=self.files)
        self.view.pack(side="left",padx=(6,0))
        box=ttk.Frame(f)
        box.pack(fill="both",expand=True)
        cols=("Quantization","Download","Est. free RAM","Parts","File")
        self.table=t=ttk.Treeview(box,columns=cols,show="headings",selectmode="browse",height=5)
        for key,width in zip(cols,(130,108,132,54,275)):
            t.heading(key,text=key,anchor="w")
            t.column(key,width=width,stretch=key=="File",minwidth=40)
        scroll=ttk.Scrollbar(box,command=t.yview)
        t.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right",fill="y")
        t.pack(side="left",fill="both",expand=True)
        t.bind("<<TreeviewSelect>>",self.selected)
        ttk.Label(f,textvariable=self.note,wraplength=710,justify="left").pack(anchor="w",pady=6)
        save=ttk.Frame(f)
        save.pack(fill="x")
        ttk.Label(save,text="Save to").pack(side="left")
        self.folder=ttk.Entry(save,textvariable=owner.folder)
        self.folder.pack(side="left",expand=True,fill="x",padx=5)
        self.browse=ttk.Button(save,text="Choose…",command=owner.select_folder)
        self.browse.pack(side="left")
        self.download=ttk.Button(save,text="Download selected",state="disabled",command=self.fetch)
        self.download.pack(side="left",padx=(5,0))
        self.repo.trace_add("write",self.invalidate)

    def invalidate(self,*_):
        self.rows=[]
        self.table.delete(*self.table.get_children())
        self.download.configure(state="disabled")
        self.note.set("Choose View files to compare quantizations. Check the source and license before downloading.")

    def busy(self,value):
        for widget in (self.go,self.popular,self.view,self.browse,self.input,self.folder,self.repos):
            widget.configure(state="disabled" if value else "normal")
        if value:self.download.configure(state="disabled")
        else:self.selected()

    def choose(self,event):
        if self.owner.busy:return
        row=self.results.identify_row(event.y) if event.keysym!="Return" else self.results.focus()
        if not row:return
        self.repo.set(self.results.set(row,"repo"))
        self.files()

    def show_popular(self):
        self.query.set("")
        self.search()

    def search(self):
        if self.owner.busy:return
        term=self.query.get()
        self.results.delete(*self.results.get_children())
        self.repo.set("")
        self.repos.configure(values=())
        self.owner.start(lambda:hub.search(term),"Searching Hugging Face…",self.found)

    def found(self,items):
        self.repos.configure(values=items)
        for i,name in enumerate(items):self.results.insert("","end",iid=str(i),values=(name,))
        if items:self.repos.current(0)
        self.message=(f"{len(items)} live repositories · Select a row to view quantizations and download sizes."
                      if items else "No public GGUF results. Try a shorter search.")
        self.owner.status.set(self.message)
        self.repos.focus_set()

    def files(self):
        if self.owner.busy:return
        name=self.repo.get().strip()
        self.invalidate()
        self.owner.start(lambda:hub.listing(name,self.owner.context),"Reading files and estimating memory…",self.show)

    def show(self,rows):
        self.rows=rows
        try:self.memory=pc.available()
        except OSError:self.memory=None
        for i,(v,s) in enumerate(rows):
            ram=("≥ " if s["minimum_only"] else "")+size(s["available_ram_bytes"])
            self.table.insert("","end",iid=str(i),values=(v.quant,size(v.size),ram,len(v.parts),v.name))
        self.message=f"{len(rows)} options · {rows[0][1]['context']:,} tokens · "
        self.message+=("Minimum excludes the context cache." if rows[0][1]["minimum_only"]
                       else "Shared header estimate includes cache and reserve. GPU limits may differ.")
        self.owner.status.set(self.message)
        self.table.selection_set("0")
        self.table.focus("0")
        self.selected()

    def selected(self,event=None):
        selection=self.table.selection()
        if not selection or not self.rows or self.owner.busy:return
        v,s=self.rows[int(selection[0])]
        estimate=s["available_ram_bytes"]
        fit="Available RAM unknown"
        if self.memory is not None:
            fit=f"{size(self.memory)} available"
            if self.memory<estimate:fit+=" · May need a smaller model or context"
        self.note.set(v.name+"\n"+fit+(" · SHA-256 provided" if s["checksums"] else " · Missing publisher checksum"))
        self.download.configure(state="normal")

    def fetch(self):
        selection=self.table.selection()
        if not selection or self.owner.busy or not self.rows:return
        variant=self.rows[int(selection[0])][0]
        self.owner.start_download(variant)
