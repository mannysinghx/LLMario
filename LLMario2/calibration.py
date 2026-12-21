"""Passive crossover on normal launches. Only bucketed rates leave the session."""
from pathlib import Path
import hashlib,json,math,os,platform,statistics,subprocess,tempfile,time

def battery():
    import power_source
    return power_source.read() is True

def stamp(p):
    s=Path(p).stat()
    return [str(p),s.st_size,s.st_mtime_ns,s.st_ino]

def winner(history):
    # ABBA. Require two independent pair wins and comparable workloads.
    if len(history)<4:return ("base","lean","lean","base")[len(history)]
    keys=set.intersection(*(set(x) for x in history))
    if not keys:return "base"
    for a,b in [(0,1),(3,2)]:
        ratios=[history[b][k]/history[a][k] for k in keys]
        if max(ratios)>1.05 or statistics.median(ratios)>.95:return "base"
    return "lean"

class Session:
    def __init__(self,state,worker,model,ctx,threads,policy="auto",placement=None):
        self.samples={}
        self.history=[]
        self.path=None
        self.profile="base"
        if policy=="eco" or (policy=="auto" and battery()):
            self.profile="eco"
            return
        if policy not in ("auto","prefill"):return
        try:
            files=[stamp(Path(model["path"]).parent/f["name"]) for f in model["files"]] if len(model["files"])>1 else [stamp(model["path"])]
            identity=[3,placement,platform.platform(),platform.machine(),platform.processor(),threads,ctx,stamp(worker),files]
            key=hashlib.sha256(json.dumps(identity).encode()).hexdigest()
            self.path=Path(state)/("rates-"+key+".json")
            # Shared guest filesystems may timestamp a just-renamed file slightly ahead.
            if self.path.is_file() and -1<=time.time()-self.path.stat().st_mtime<30*86400:
                rows=json.loads(self.path.read_text())
                if isinstance(rows,list) and len(rows)<=4 and all(isinstance(r,dict) and r and all(type(x) in (int,float) and 0<x<600 for x in r.values()) for r in rows):
                    self.history=rows
            self.profile=winner(self.history)
        except (OSError,ValueError,OverflowError):pass

    def observe(self,prompt,cached,tokens,visible,elapsed,stop):
        if not self.path or len(self.history)>=4 or stop!="stop" or not visible or not prompt:return
        def add(key,value):
            if math.isfinite(value) and 0<value<600:self.samples.setdefault(key,[]).append(value)
        if any(type(x)!=int or x<0 for x in (tokens,prompt)) or (cached is not None and type(cached)!=int):return
        if tokens>=24 and elapsed>visible:
            add(f"d{max(8,int(prompt).bit_length())}",(elapsed-visible)/(tokens-1))
        if cached is not None and prompt-cached>=512:
            add(f"p{int(prompt-cached).bit_length()}",visible/(prompt-cached))
    def save(self):
        if not self.path or not self.samples or len(self.history)>=4:return
        rates={k:statistics.median(v) for k,v in self.samples.items()}
        try:
            with tempfile.NamedTemporaryFile(mode="w",dir=self.path.parent,delete=False) as f:
                json.dump(self.history+[rates],f)
            os.replace(f.name,self.path)
        except OSError:pass
