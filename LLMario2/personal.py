"""Launch a private single-user LLMario instance for a local GGUF."""
import argparse, json, os, platform, re, subprocess, tempfile, time, tomllib
from pathlib import Path

ROOT=Path(__file__).resolve().parent
LINUX=platform.system()=="Linux"
BIN=ROOT/("linux" if LINUX else "bin")
from platforms import binaries
GATEWAY,WORKER=binaries(ROOT)
STOCK=WORKER.parent/"upstream"/"llama-server.exe" if os.name=="nt" else WORKER.with_name("llama-server")
ENGINES={"native":"LLMario2 Native","llamacpp":"llama.cpp"}

def engine_worker(engine):
    import portable
    if engine=="native":
        return portable.locate_worker(WORKER)
    if engine!="llamacpp":
        raise ValueError("Choose LLMario2 Native or llama.cpp.")
    if not STOCK.is_file() or not os.access(STOCK,os.X_OK):
        raise FileNotFoundError(f"Install upstream llama-server at {STOCK} or select LLMario2 Native.")
    return STOCK

def bundled(worker):
    return worker in (WORKER, STOCK) and (GATEWAY.is_file() or (os.name=="nt" and WORKER.parent.name=="windows-amd64" and worker.is_file()))

M=1024**2

def environment(home):
    env={k:v for k,v in os.environ.items() if not k.startswith(("LLMARIO_","OLLAMA_"))}
    env.update(HOME=str(home),LLMARIO_HOME=str(home),TMPDIR=str(home),XDG_CACHE_HOME=str(home/"cache"),
               HF_HOME=str(home/"hf"),HF_HUB_OFFLINE="1",PYTHONDONTWRITEBYTECODE="1")
    return env

def gguf_env(home):
    # The private GGUF process uses absolute binary paths and needs no Python backend.
    env=environment(home)
    if platform.system()=="Darwin":
        env["PATH"]=os.defpath
    return env

def cgroup_available(limit,used,stat):
    # A closed mmap can remain on the active file list. Count only the clean,
    # unmapped portion, bounded by both page lists and resident file bytes.
    pages=stat.get("active_file",0)+stat.get("inactive_file",0)
    pinned=sum(stat.get(key,0) for key in ("file_mapped","file_dirty","file_writeback","shmem"))
    reclaimable=max(0,min(pages,stat.get("file",0))-pinned)
    return max(0,limit-used+min(used,reclaimable))

def available():
    if LINUX:
        mem=int(re.search(r"MemAvailable:\s*(\d+)",Path("/proc/meminfo").read_text())[1])*1024
        group=Path("/sys/fs/cgroup")
        if (group/"memory.max").exists():
            limit=(group/"memory.max").read_text().strip()
            if limit.isdigit():
                stat=dict(line.split() for line in (group/"memory.stat").read_text().splitlines())
                mem=min(mem,cgroup_available(int(limit),int((group/"memory.current").read_text()),{k:int(v) for k,v in stat.items()}))
        return mem
    if platform.system()=="Darwin":
        import fast_header
        reader = fast_header.memory_reader()
        if reader:
            measured = reader()
            if measured >= 0:
                return measured
        text=subprocess.check_output(["vm_stat"],text=True)
        size=int(re.search(r"page size of (\d+)",text)[1])
        pressure=int(subprocess.check_output(["sysctl","-n","kern.memorystatus_vm_pressure_level"]))
        if pressure>=4:return 0
        return size*sum(int(re.search("Pages "+k+r":\s*(\d+)",text)[1]) for k in ("free","inactive"))
    if os.name=="nt":
        import ctypes
        info=(ctypes.c_uint64*8)()
        info[0]=ctypes.sizeof(info)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(info)):
            raise OSError("Cannot detect available RAM")
        return info[2]
    import psutil
    return psutil.virtual_memory().available

def runtime_bytes(size):
    return size+max(1536*M,size//5)+128*M


def estimate(model,n):
    s=model.get("shape",{})
    groups=s.get("kv_groups") or [dict(layers=s.get("n_layers"),n_kv_heads=s.get("n_kv_heads"),head_dim=s.get("head_dim"))]
    kv=s.get("state_bytes_per_seq",0)
    for g in groups:
        if not all(isinstance(g.get(k),int) and g[k]>0 for k in ("layers","n_kv_heads","head_dim")):
            raise ValueError("Incomplete cache metadata. Refresh the model or use the original launcher.")
        kv+=4*g["layers"]*g["n_kv_heads"]*g["head_dim"]*min(n,g.get("window") or n)
    lazy=model.get("on_demand_bytes",0)
    if (model.get("architecture")=="qwen4exp" and 0<lazy<model["size_bytes"]
            and platform.system()=="Darwin" and platform.machine()=="arm64"):
        # Bundled mapped Qwen4 uses on-demand PLE reads. Budget 2 GiB for
        # graph, recurrent state and staging plus KV and the normal 20% reserve.
        return model["size_bytes"]-lazy+2048*M+kv
    return runtime_bytes(model["size_bytes"])+kv

def admission(model, n):
    """Minimum available bytes for this context, including the 20% reserve."""
    return (estimate(model,n)*5+3)//4

def mapped_cpu_model(model):
    """Working set for explicit CPU mmap without repacking. Keep the full file size elsewhere."""
    pageable=model.get("pageable_expert_bytes",0)
    if 0<pageable<model["size_bytes"]:
        return dict(model,size_bytes=model["size_bytes"]-pageable)
    return model

def plan(model,memory,requested=8192):
    if model["format"]!="gguf" or requested<512:raise ValueError("Expected a GGUF and at least 512 tokens")
    n=min(requested,model["shape"].get("context_max") or requested)
    budget=memory*4//5
    while n>=512:
        needed=estimate(model,n)
        if needed<=budget:
            return dict(context=n,requested=requested,estimated_bytes=needed,available_bytes=memory,
                        reduced=n<requested,cache_mib=128 if n>=4096 else 0)
        # Monotone KV estimate. Keep the largest 256-token block that fits.
        lo,hi=1,(n-1)//256
        while lo<hi:
            mid=(lo+hi+1)//2
            if estimate(model,mid*256)<=budget:lo=mid
            else:hi=mid-1
        n=lo*256
    minimum=admission(model,512)
    raise MemoryError(f"Needs about {minimum/2**30:.2f} GiB RAM for 512 tokens including reserve. "
                      f"Currently {memory/2**30:.2f} GiB RAM available. Close unused apps or select a smaller model.")

def install(path,home):
    path=path.resolve(strict=True)
    if path.suffix.lower()!=".gguf" or not path.is_file():raise ValueError("Select a local GGUF file")
    home.mkdir(parents=True,exist_ok=True)
    if (home/"registry.toml").exists():raise FileExistsError(home)
    start=time.perf_counter()
    subprocess.run([GATEWAY,"model","add",path,"--name","local"],env=gguf_env(home),check=True,capture_output=True)
    model=tomllib.loads((home/"registry.toml").read_text())["models"][0]
    if not model.get("chat_template"):raise ValueError("Select an instruction model with a chat template")
    return model,time.perf_counter()-start

def configure(home,model,requested=8192,limit=None):
    free=available()
    p=plan(model,min(free,limit) if limit is not None else free,requested)
    args=["--cache-ram",str(p["cache_mib"])]
    if LINUX and hasattr(os,"sched_getaffinity"):
        count=str(min(8,len(os.sched_getaffinity(0))))
        args+=["--threads",count,"--threads-batch",count]
    cfg=f'''[runtime]
profile = "latency"
context = {p["context"]}
retained_sessions = 1
[backends.llamacpp]
server_path = {json.dumps(str(WORKER))}
speculative = "off"
extra_args = {json.dumps(args)}
'''
    (home/"config.toml").write_text(cfg)
    (home/"plan.json").write_text(json.dumps(p,indent=2))
    return p

def command(port):
    return [str(GATEWAY),"serve","--host","127.0.0.1","--port",str(port),"--preload","local"]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",type=Path)
    parser.add_argument("--context",type=int,default=8192)
    parser.add_argument("--port",type=int,default=12514)
    parser.add_argument("--dry-run",action="store_true")
    a=parser.parse_args()
    if not 1<=a.port<=65535:parser.error("Invalid port")
    if not all(x.is_file() for x in (GATEWAY,WORKER)):parser.error("No matching runtime installed")
    with tempfile.TemporaryDirectory(dir=ROOT/"tmp") as folder:
        work=Path(folder)
        try:
            model,seconds=install(a.model,work)
            p=configure(work,model,a.context)
        except subprocess.CalledProcessError as e:parser.error(e.stderr.decode(errors="replace"))
        except (OSError,ValueError,MemoryError) as e:parser.error(str(e))
        print(json.dumps(dict(**p,registration_s=seconds,model="local",port=a.port)),flush=True)
        if not a.dry_run:
            child=subprocess.Popen(command(a.port),env=gguf_env(work))
            try:return child.wait()
            except KeyboardInterrupt:
                child.terminate();child.wait(60)
if __name__=="__main__":raise SystemExit(main())
