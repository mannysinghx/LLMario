"""Route a trusted llama-server using only devices exposed by that executable."""
from dataclasses import dataclass, asdict
import re
import os
import subprocess

@dataclass(frozen=True)
class Device:
    id: str
    name: str
    total_mib: int
    free_mib: int

    @property
    def family(self):
        prefix = re.sub(r"[0-9]+$", "", self.id).lower()
        return {"mtl":"metal", "hip":"rocm", "rocm":"rocm"}.get(prefix, prefix)

@dataclass(frozen=True)
class Inventory:
    devices: tuple
    selector: bool
    layers: str
    status: str
    vulkan_worker: str = ""

    def summary(self):
        return dict(status=self.status, device_control=self.selector, cpu_control=bool(self.selector or self.layers),
                    devices=[dict(**asdict(d),family=d.family) for d in self.devices])

LINE = re.compile(r"\s*([A-Za-z][A-Za-z0-9_.-]{0,62}):\s+(.+?)\s+\((\d+) MiB,\s*(\d+) MiB free\)\s*")

def parse(text):
    items = {}
    for line in text.splitlines():
        match = LINE.fullmatch(line)
        if not match:
            continue
        key,name,total,free = match.groups()
        if key.upper() in {"CPU","BLAS","RPC","NONE"} or not re.search(r"\d$",key):
            continue
        if len(total)>10 or len(free)>10 or int(free)>int(total):
            continue
        items[key]=Device(key,name[:160],int(total),int(free))
    return tuple(items.values())

def inspect(worker, options=None, *, enumerate_devices=True):
    # Both packaged workers implement these switches. External builds vary.
    flags = {"--device","--list-devices","--n-gpu-layers"} if options is None else set(
        re.findall(r"(?<![\w-])--[a-z0-9-]+",options))
    selector = "--device" in flags
    layers = next((s for s in ("--n-gpu-layers","--gpu-layers") if s in flags),"")
    if not enumerate_devices:
        # Explicit CPU placement requires only the supported control flags.
        # The diagnostic inventory still enumerates accelerators separately.
        return Inventory((),selector,layers,"explicit CPU")
    if "--list-devices" not in flags:
        return Inventory((),selector,layers,"unsupported")
    try:
        result=subprocess.run([str(worker),"--list-devices"],capture_output=True,
                              text=True,errors="replace",timeout=8,
                              creationflags=subprocess.CREATE_NO_WINDOW if os.name=="nt" else 0)
        if result.returncode==0:
            text=result.stdout+"\n"+result.stderr
            found=parse(text)
            if found or "Available devices:" in text:
                return Inventory(found,selector,layers,"ok" if found else "no accelerator reported")
    except (OSError,subprocess.TimeoutExpired):
        pass
    return Inventory((),selector,layers,"probe failed")

def windows_inventory(root, preference):
    """Use the actual GPU runtime as the driver probe. CPU runs independently."""
    if preference=="cpu":
        return Inventory((),False,"--n-gpu-layers","explicit CPU")
    gpu = root / "vulkan" / "llama-server.exe"
    if not gpu.is_file():
        return Inventory((),False,"--n-gpu-layers","Vulkan runtime unavailable")
    probe = inspect(gpu)
    cards = tuple(d for d in probe.devices if d.family=="vulkan" and
                  not re.search(r"llvmpipe|lavapipe|swiftshader|software rasterizer|microsoft basic",d.name,re.I))
    status = "Vulkan" if cards else ("Vulkan probe failed" if probe.status=="probe failed" else "No supported Vulkan GPU")
    return Inventory(cards,True,"--n-gpu-layers",status,str(gpu))


def offloaded_layers(log):
    matches = re.findall(r"offloaded (\d+)/\d+ layers to GPU", log)
    return int(matches[-1]) if matches else 0


def choose(inventory, preference, estimate):
    """Return a requested device, CPU, or None for worker-managed placement."""
    if preference=="cpu":
        if not (inventory.selector or inventory.layers):
            raise ValueError("This worker cannot enforce CPU placement.")
        return "cpu"
    if inventory.status=="Vulkan runtime unavailable" or (inventory.vulkan_worker and not os.path.isfile(inventory.vulkan_worker)):
        return "cpu"
    if inventory.vulkan_worker:
        # Leave room for the display and driver. The worker fits the layer
        # count to the remaining dedicated or shared device memory.
        cards = [d for d in inventory.devices if d.free_mib >= 512 and
                 (preference=="auto" or preference.casefold()==d.id.casefold())]
        return max(cards,key=lambda d:d.free_mib,default="cpu")
    if preference!="auto":
        for device in inventory.devices:
            if inventory.selector and device.id.casefold()==preference.casefold():
                return device
        raise ValueError("Device unavailable. Use --doctor to list devices or choose auto.")
    if not inventory.selector or not inventory.devices:
        return None
    # Avoid pinning to a single card when partial or multi-device offload is needed.
    available=[d for d in inventory.devices if (d.free_mib<<20)*9 >= estimate*10]
    return max(available,key=lambda d:d.free_mib,default=None)

def apply(cmd,plan,inventory,preference,native):
    selected=choose(inventory,preference,plan["estimated_bytes"])
    def flag(key,value):
        if key in cmd:cmd[cmd.index(key)+1]=str(value)
        else:cmd.extend([key,str(value)])
    if selected=="cpu" or (native in ("cpu-arm","cpu-x64") and selected is None):
        if inventory.layers:flag(inventory.layers,0)
        if inventory.selector:flag("--device","none")
        plan.pop("metal_chunk",None)
        route="cpu"
    elif inventory.status=="native Metal":
        # A single integrated GPU shares the memory already checked by the planner.
        # Keep the bundled worker's default routing and CPU recovery switches.
        route="metal"
    elif selected:
        flag("--device",selected.id)
        if inventory.vulkan_worker:
            cmd[0]=inventory.vulkan_worker
            flag(inventory.layers,"auto")
            flag("--fit","on")
            flag("--fit-target","384")
            # b13132 suppresses the offloaded layer count at its default level (3).
            flag("--log-verbosity","4")
            # Warm up before handing the session to the user so allocation
            # failures can still recover without replaying a prompt.
            if "--no-warmup" in cmd:cmd.remove("--no-warmup")
            plan.update(backend="vulkan",selection="worker")
        # External workers retain their own layer split when memory is tight.
        if not inventory.vulkan_worker and inventory.layers and (selected.free_mib<<20)*9 >= plan["estimated_bytes"]*10:
            flag(inventory.layers,999)
        route=selected.id
        plan["device_name"]=selected.name
    else:
        route="worker"
        if native=="metal" and "--n-gpu-layers" in cmd:
            i=cmd.index("--n-gpu-layers")
            del cmd[i:i+2]
    plan.update(route=route,probe_status=inventory.status)
    plan["cache_profile"]=[plan.get("profile","base"),route,plan.get("device_name","")]
    return route

def lost_accelerator(native,route,preference,inventory):
    """True when a Windows launch lands on the CPU although a GPU was wanted or listed."""
    return (native=="cpu-x64" and preference!="cpu" and route=="cpu"
            and (preference!="auto" or bool(inventory.devices)
                 or inventory.status in ("Vulkan probe failed","Vulkan runtime unavailable")))

def for_launch(worker,options,native,preference):
    if native=="cpu-x64" and worker is not None:
        root=worker.parent.parent if worker.parent.name=="upstream" else worker.parent
        return windows_inventory(root,preference)
    # CPU-only builds need no extra process.
    if native in ("cpu-arm","cpu-x64") and preference in ("auto","cpu"):
        return Inventory((),False,"--n-gpu-layers","bundled CPU")
    if native=="metal" and preference=="auto":
        return Inventory((),True,"--n-gpu-layers","native Metal")
    if preference=="cpu":
        return inspect(worker,options,enumerate_devices=False)
    return inspect(worker,options)
