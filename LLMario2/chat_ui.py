"""Local chat layout and session navigation. Conversation state never goes to disk."""
from pathlib import Path
import json
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk, font

import library

PAPER="#ffffff"
SIDE="#f6f6f9"
LINE="#e4e4eb"
INK="#191923"
MUTED="#666679"
VIOLET="#5656e9"
SOFT="#ececff"
FONT="Helvetica"
KEY="Command" if sys.platform=="darwin" else "Control"


def frame(parent,color=PAPER,**kw):
    return tk.Frame(parent,bg=color,**kw)


def label(parent,text="",size=13,color=INK,bold=False,**kw):
    return tk.Label(parent,text=text,bg=parent.cget("bg"),fg=color,
                    font=(FONT,size,"bold" if bold else "normal"),**kw)


def action(parent,text,command,kind=""):
    return ttk.Button(parent,text=text,command=command,style=kind+"TButton")


def theme(root):
    style=ttk.Style(root)
    style.theme_use("clam")
    style.configure(".",background=PAPER,foreground=INK,font=(FONT,13),bordercolor=LINE,
                    focuscolor=VIOLET,fieldbackground=PAPER,selectbackground=VIOLET,selectforeground=PAPER)
    for kind,bg,fg,hover,border in [("",PAPER,INK,SIDE,LINE),("Primary.",VIOLET,PAPER,"#4545ce",VIOLET),
                                    ("Nav.",SIDE,INK,SOFT,SIDE),("Stop.","#fce9eb","#ad293a","#ffdadd","#fce9eb")]:
        name=kind+"TButton"
        style.configure(name,background=bg,foreground=fg,lightcolor=bg,darkcolor=bg,bordercolor=border,
                        padding=(10,7),anchor="w" if kind=="Nav." else "center",width=0,
                        font=(FONT,13,"bold" if kind else "normal"))
        style.map(name,background=[("disabled",SIDE),("active",hover)],foreground=[("disabled","#9292a2")],
                  bordercolor=[("focus",VIOLET),("active",VIOLET)])
    style.configure("TCombobox",padding=5,arrowsize=14)
    style.map("TCombobox",fieldbackground=[("readonly",PAPER)],foreground=[("readonly",INK)])
    style.configure("Treeview",rowheight=26,background=PAPER,fieldbackground=PAPER)
    style.map("Treeview",background=[("selected",SOFT)],foreground=[("selected","#3737ae")])
    style.configure("Treeview.Heading",background=SIDE,font=(FONT,12,"bold"),padding=(4,5))
    style.configure("TNotebook.Tab",padding=(14,7))
    style.map("TNotebook.Tab",background=[("selected",SOFT)],foreground=[("selected",VIOLET)])
    style.configure("TProgressbar",background=VIOLET,troughcolor=SIDE)
    root.option_add("*TCombobox*Listbox.font",(FONT,13))


class ChatLayout:
    def build(self,state):
        root=self.root
        theme(root)
        self.state=state
        self.busy=False
        self.current=None
        self.active=None
        self.next_id=0
        self.conversations={}
        self.turns=[]
        self.lines=[]
        self.model_paths={}
        self.status=tk.StringVar(value="Choose a model to get started.")
        self.summary=tk.StringVar(value="No model loaded")
        self.started=0
        self.stats=tk.StringVar(value="Send a message to see reply speed.")
        self.timer=tk.StringVar()
        self.badge=tk.StringVar(value="Offline")
        self.logo=tk.PhotoImage(file=str(Path(__file__).with_name("brand.png")))
        self.small_logo=self.logo.subsample(4)
        self.large_logo=self.logo.subsample(2)
        sidebar=frame(root,SIDE,width=226)
        sidebar.pack(side="left",fill="y")
        sidebar.pack_propagate(False)
        frame(root,LINE,width=1).pack(side="left",fill="y")
        brand=frame(sidebar,SIDE)
        brand.pack(fill="x",padx=18,pady=(22,18))
        label(brand,image=self.small_logo).pack(side="left",padx=(0,9))
        label(brand,"LLMario",18,bold=True).pack(anchor="w")
        label(brand,"Local models",11,MUTED).pack(anchor="w")
        self.clear=action(sidebar,"＋   New chat",self.reset,"Primary.")
        self.clear.pack(fill="x",padx=14)
        label(sidebar,"CHATS",11,MUTED,True).pack(anchor="w",padx=18,pady=(26,6))
        foot=frame(sidebar,SIDE)
        foot.pack(side="bottom",fill="x",padx=13,pady=14)
        frame(foot,LINE,height=1).pack(fill="x",pady=8)
        self.find=action(foot,"Models",self.discover,"Nav.")
        self.download=action(foot,"Hugging Face…",lambda:self.discover(True),"Nav.")
        self.settings_btn=action(foot,"Settings",self.settings,"Nav.")
        for button in (self.find,self.download,self.settings_btn):button.pack(fill="x")
        label(foot,"Chats stay in this session",11,MUTED).pack(anchor="w",padx=10,pady=(10,0))
        self.delete=action(sidebar,"Remove chat",self.remove_chat,"Nav.")
        self.chats=tk.Listbox(sidebar,bg=SIDE,fg=INK,highlightthickness=0,relief="flat",activestyle="none",
                              font=(FONT,14),selectbackground=SOFT,selectforeground=VIOLET,exportselection=False)
        self.chats.pack(fill="both",expand=True,padx=16)
        self.chat_font=font.Font(font=self.chats.cget("font"))
        self.chats.bind("<<ListboxSelect>>",self.resume)

        main=frame(root)
        main.pack(fill="both",expand=True)
        bar=frame(main)
        bar.pack(fill="x",padx=20,pady=14)
        self.models=ttk.Combobox(bar,state="readonly",width=20)
        self.models.pack(side="left",fill="x",expand=True)
        self.models.bind("<<ComboboxSelected>>",self.select_model)
        self.model_menu()
        self.pill=label(bar,textvariable=self.badge,size=12,color=MUTED,padx=9,pady=5)
        self.pill.pack(side="left",padx=8)
        self.unload=action(bar,"Unload",self.release)

        action(bar,"Monitor",self.monitor).pack(side="right",padx=(6,0))
        frame(main,LINE,height=1).pack(fill="x")
        bottom=frame(main,padx=26,pady=12)
        bottom.pack(fill="x",side="bottom")
        tools=frame(bottom,height=38)
        tools.pack(fill="x",pady=(0,6))
        tools.pack_propagate(False)
        self.copy=action(tools,"Copy reply",self.copy_reply)
        label(tools,textvariable=self.status,size=12,color=MUTED,wraplength=415,justify="left").pack(side="left")
        box=frame(bottom,highlightbackground="#c8c8dc",highlightthickness=1,padx=10,pady=10)
        box.pack(fill="x")
        self.send=action(box,"Send ↑",self.submit,"Primary.")
        self.send.pack(side="right",anchor="s")
        self.cancel=action(box,"Stop",self.stop.set,"Stop.")
        self.attach=action(box,"Attach…",self.file)
        self.attach.pack(side="left",anchor="s")
        self.entry=tk.Text(box,height=2,width=1,wrap="word",bg=PAPER,fg=INK,insertbackground=INK,
                           relief="flat",padx=9,pady=5,font=(FONT,15),highlightthickness=0,undo=True)
        self.entry.pack(fill="x",expand=True)
        self.entry.bind("<Return>",self.enter)
        self.entry.bind("<FocusIn>",lambda e:box.configure(highlightbackground=VIOLET))
        self.entry.bind("<FocusOut>",lambda e:box.configure(highlightbackground="#c8c8dc"))
        label(bottom,"Runs locally   ·   Enter to send   ·   Shift+Enter for a new line",11,MUTED).pack(pady=(8,0))
        area=frame(main)
        area.pack(fill="both",expand=True,padx=20)
        self.transcript=tk.Text(area,bg=PAPER,fg=INK,relief="flat",highlightthickness=0,wrap="word",
                                font=(FONT,15),padx=14,pady=10,spacing2=4,state="disabled",width=1,height=3)
        self.transcript.pack(fill="both",expand=True)
        self.transcript.tag_configure("speaker",font=(FONT,12,"bold"),foreground=VIOLET,spacing1=19,spacing3=5)
        self.transcript.tag_configure("user",justify="right",background="#f0f0f6",lmargin1=50,lmargin2=50,spacing1=8,spacing3=8)
        self.transcript.tag_configure("meta",font=(FONT,11),foreground=MUTED,spacing1=6)
        self.welcome=frame(area)
        self.entry_hint=label(box,"Message a local model…",14,MUTED)
        self.entry_hint.bind("<Button-1>",lambda e:self.entry.focus_set())
        self.entry.bind("<FocusIn>",lambda e:self.entry_hint.place_forget(),add="+")
        self.entry.bind("<FocusOut>",lambda e:self.placeholder(),add="+")
        label(self.welcome,image=self.large_logo).pack(pady=8)
        self.headline=label(self.welcome,"Chat with a local model",23,bold=True)
        self.headline.pack()
        self.subtitle=label(self.welcome,"Choose a model on this Mac or download one to begin." if sys.platform=="darwin"
                            else "Choose a local model or download one to begin.",14,MUTED)
        self.subtitle.pack(pady=(6,16))
        self.start_actions=frame(self.welcome)
        self.start_actions.pack()
        self.choose=action(self.start_actions,"Open file…",self.pick)
        self.choose.pack(side="right",padx=4)
        self.get_model=action(self.start_actions,"Download model",lambda:self.discover(True))
        self.get_model.pack(side="right",padx=4)
        self.library=action(self.start_actions,"My models",self.discover,"Primary.")
        self.library.pack(side="right",padx=4)

        self.make_settings()
        self.refresh_chats()
        root.bind(f"<{KEY}-n>",lambda e:self.reset() if not self.busy else None)
        root.bind(f"<{KEY}-o>",lambda e:self.pick() if not self.busy else None)
        root.bind(f"<{KEY}-comma>",lambda e:self.settings())
        root.bind(f"<{KEY}-Shift-M>",lambda e:self.monitor())
        root.bind("<Escape>",lambda e:self.stop.set() if self.cancel.instate(["!disabled"]) else None)
        self.refresh_models()

    def placeholder(self):
        if self.ready and not self.entry.get("1.0","end-1c") and self.root.focus_get()!=self.entry:
            self.entry_hint.place(in_=self.entry,x=8,y=5)
        else:self.entry_hint.place_forget()

    def make_settings(self):
        win=self.options=tk.Toplevel(self.root)
        win.withdraw()
        win.title("Settings")
        win.configure(bg=PAPER,padx=22,pady=18)
        win.resizable(False,False)
        win.protocol("WM_DELETE_WINDOW",win.withdraw)
        win.bind("<Escape>",lambda e:win.withdraw())
        label(win,"Settings",20,bold=True).grid(row=0,column=0,sticky="w")
        label(win,"Engine, device, speed and context apply on the next load.",12,MUTED).grid(row=1,columnspan=2,pady=(6,14))
        for i,(name,title,choices,value) in enumerate([
            ("backend","Inference engine",("LLMario2 Native","llama.cpp"),"LLMario2 Native"),
            ("device","Device",("auto","cpu"),"auto"),("power","Performance",("auto","eco","fixed","learn"),"auto"),
            ("context","Context length",(4096,8192,12288,16384,24576,32768,65536),"8192"),
            ("thinking","Thinking",("auto","default"),"auto")],2):
            label(win,title).grid(row=i,column=0,sticky="w")
            widget=ttk.Combobox(win,values=choices,width=17,state="readonly")
            widget.set(value)
            widget.grid(row=i,column=1,pady=5,sticky="ew")
            setattr(self,name,widget)
        label(win,"Diagnostics",14,bold=True).grid(row=7,column=0,sticky="w",pady=(18,6))
        self.doctor=action(win,"Check setup",self.inspect)
        self.answers=action(win,"Test answers…",self.assess)
        self.check=action(win,"Check cache…",self.check_cache)
        for index,button in enumerate((self.doctor,self.answers,self.check)):
            button.grid(row=8+index//2,column=index%2,pady=3,padx=3,sticky="ew")
        action(win,"Done",win.withdraw,"Primary.").grid(row=9,column=1,sticky="ew",padx=3)
        label(win,textvariable=self.status,size=12,color=MUTED,wraplength=325,justify="left").grid(row=10,columnspan=2,pady=9)

    def settings(self):
        self.options.deiconify()
        self.options.lift()

    def monitor(self):
        if hasattr(self,"details") and self.details.winfo_exists():
            self.details.destroy()
            return
        win=self.details=tk.Toplevel(self.root)
        win.title("Monitor")
        win.configure(bg=PAPER,padx=22,pady=18)
        win.bind("<Escape>",lambda e:win.destroy())
        for title,variable in (("Model",self.summary),("Status",self.status),("Latest reply",self.stats)):
            label(win,title,12,VIOLET,True).pack(anchor="w",pady=(12,3))
            label(win,textvariable=variable,wraplength=380,justify="left").pack(anchor="w")
        label(win,textvariable=self.timer,size=13,color=MUTED).pack(anchor="w",pady=6)

    def copy_reply(self):
        self.root.clipboard_clear()
        self.root.clipboard_append(self.output)

    def model_menu(self):
        self.models.configure(values=[*self.model_paths,"My models…","Open file…","Download model…"])
        self.models.set(next((k for k,p in self.model_paths.items() if p==self.current),
                             self.current.name if self.current else "Choose a model…"))

    def select_model(self,event):
        key=self.models.get()
        self.model_menu()
        if key in self.model_paths:self.load(self.model_paths[key])
        elif key=="Open file…":self.pick()
        else:self.discover(key=="Download model…")

    def refresh_models(self):
        def scan():
            try:
                paths=[self.state/"models"]
                config=self.state/"model-folders.json"
                if config.is_file():
                    paths.extend(Path(v) for v in json.loads(config.read_text())[:24] if isinstance(v,str) and Path(v).is_absolute())
                roots=[v for v in paths if v.is_dir()]
                if roots:self.events.put(("library",library.scan(roots,4096,recursive=True)[1]))
            except (OSError,ValueError,TypeError,KeyError):pass
        threading.Thread(target=scan,daemon=True).start()

    def install_menu(self,items):
        for item in items:
            if item.path in self.model_paths.values() or not item.context:continue
            name=item.title
            key=name
            n=1
            while key in self.model_paths:
                n+=1
                key=f"{name} · {item.path.parent.name} ({n})"
            self.model_paths[key]=item.path
        self.model_menu()

    def display(self,busy,answer):
        self.busy=busy
        self.placeholder()
        self.models.configure(state="disabled" if busy else "readonly")
        self.chats.configure(state="disabled" if busy else "normal")
        for button in (self.library,self.get_model,self.clear):button.configure(state="disabled" if busy else "normal")
        self.delete.configure(state="normal" if self.active is not None and not busy else "disabled")
        if self.active is not None:self.delete.pack(side="bottom",fill="x",padx=14)
        else:self.delete.pack_forget()
        if self.ready:self.unload.pack(side="left")
        else:self.unload.pack_forget()
        self.unload.configure(state="normal" if self.ready and not busy else "disabled")
        self.entry.configure(state="normal" if self.ready or answer else "disabled")
        self.badge.set(("Generating" if answer else "Working") if busy else ("Ready" if self.ready else "No model"))
        self.pill.configure(bg="#e7f7ec" if self.ready and not busy else SIDE,fg="#167444" if self.ready and not busy else MUTED)
        if answer:
            self.send.pack_forget()
            self.cancel.pack(side="right",anchor="s",before=self.entry)
        else:
            self.cancel.pack_forget()
            self.send.pack(side="right",anchor="s",before=self.entry)
        if self.lines or busy:self.welcome.place_forget()
        else:
            if self.ready:
                self.headline.configure(text="How can I help?")
                self.subtitle.configure(text="Type a message below to start a conversation.")
                self.start_actions.pack_forget()
            else:
                self.headline.configure(text="Chat with a local model")
                self.subtitle.configure(text="Choose a local model or download one to begin.")
                self.start_actions.pack()
            self.welcome.place(relx=.5,rely=.47,anchor="center")
        if self.output and not busy:self.copy.pack(side="right")
        else:self.copy.pack_forget()

    def refresh_chats(self):
        self.chats.delete(0,"end")
        self.order=list(reversed(self.conversations))
        for key in self.order:
            title=self.conversations[key]["title"]
            if self.chat_font.measure(title)>167:
                while title and self.chat_font.measure(title+"…")>167:title=title[:-1]
                title=title.rstrip()+"…"
            self.chats.insert("end","  "+title)
        if self.active in self.order:
            i=self.order.index(self.active)
            self.chats.selection_set(i)
            self.chats.see(i)

    def save_current(self):
        if self.active is None:return
        self.conversations[self.active].update(lines=self.lines,turns=self.turns,path=self.current,output=self.output,
            draft=self.entry.get("1.0","end-1c"),document=self.document,stats=self.stats.get())

    def begin_turn(self,prompt):
        if self.active is None:
            self.next_id+=1
            self.active=self.next_id
            self.conversations[self.active]={"title":" ".join(prompt.split())[:80]}
            self.refresh_chats()
        self.started=time.monotonic()

    def tick(self):
        if self.busy and self.cancel.instate(["!disabled"]):
            self.timer.set(f"{time.monotonic()-self.started:.1f} seconds elapsed")
            self.root.after(300,self.tick)
        else:self.timer.set("")

    def resume(self,event=None):
        selected=self.chats.curselection()
        if self.busy or not selected:return
        key=self.order[selected[0]]
        if key==self.active:return
        self.save_current()
        session=self.conversations[key]
        self.blank()
        self.active=key
        self.turns=session["turns"]
        self.output=session["output"]
        self.stats.set(session["stats"])
        self.document=session["document"]
        if self.document:self.attach.configure(text="Remove "+self.document[0][:20])
        self.entry.insert("1.0",session["draft"])
        self.entry.edit_reset()
        for text,tag in session["lines"]:self.add(text,tag)
        self.refresh_chats()
        if self.current!=session["path"] or not self.ready:self.open_worker(session["path"])
        else:
            self.controls(False)
            self.status.set("Ready")
            self.entry.focus_set()

    def remove_chat(self):
        if self.active is None or self.busy:return
        del self.conversations[self.active]
        self.active=None
        self.reset()

    def release(self):
        self.reset()
        self.ready=False
        self.current=None
        self.jobs.put(("unload",None))
        self.model_menu()
        self.summary.set("No model loaded")
        self.status.set("Model unloaded.")
        self.controls(False)
