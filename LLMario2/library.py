"""Local, opt-in GGUF discovery. Search only requested locations. No persistent index."""
from collections import deque
from dataclasses import dataclass
import re
from pathlib import Path
from functools import lru_cache
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
import os
import platform
import struct

import backend
import direct
import personal as pc
import portable
import power_source

LIMIT = 128

def variant_title(path,default):
    parent=path.parent
    if parent.name.endswith(".parts"):parent=parent.parent
    if "--" in parent.name and "abliterated" in parent.name.lower():
        return parent.name.split("--",1)[0]+" · Abliterated · "+path.name.split("-00001-of-")[0]
    return default

@dataclass
class Entry:
    path: Path
    status: str
    detail: str
    model: dict | None = None
    signature: tuple = ()
    context: int = 0
    estimated: int = 0
    profile: str = ""

    @property
    def title(self):
        name=(self.model or {}).get("display_name") or self.path.name
        return variant_title(self.path,name)

    def current(self, path):
        if self.model and len(self.model.get("files",[]))>1:return None
        return self.model if path == self.path and fingerprint(path) == self.signature else None

    def summary(self):
        return dict(name=self.path.name, status=self.status, detail=self.detail,
                    architecture=(self.model or {}).get("architecture"),
                    template_controls=(self.model or {}).get("controls",{}),
                    context=self.context, estimated_mib=self.estimated // pc.M,
                    profile=self.profile)

def fingerprint(path):
    st = path.stat()
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns

@lru_cache(maxsize=LIMIT)
def read_model(path, signature):
    model=portable.metadata(path)
    # Retain descriptive GGUF filenames, but expand short aliases in the picker.
    if len(path.stem)<=12 and not model.get("display_name"):
        try:
            with path.open("rb") as header:
                fields=portable._read_fields(header,65536,True,prefix=True)
            name=fields.get("general.name")
            if isinstance(name,str) and name and "\x00" not in name:
                model=dict(model,display_name=f"{name}  ·  {path.name}")
        except (OSError,ValueError,OverflowError,struct.error):pass
    return model

def assess(path, memory, requested, device, battery, policy, mapped_cpu=False):
    try:
        before = fingerprint(path)
        # The reader only accepts split sets starting at this numbered part.
        # Never cache them by the first part's timestamp alone.
        if "-00001-of-" in path.name:
            model = portable.metadata(path)
        else:
            model = deepcopy(read_model(path, before))
        if model.get("architecture") in ("dflash","mtp"):
            return Entry(path, "Review", "Draft helper only. Choose a full chat model instead.")
        if before != fingerprint(path):
            raise ValueError("File changed during scan. Scan again.")
        try:
            plan = pc.plan(pc.mapped_cpu_model(model) if mapped_cpu else model, memory, requested)
        except MemoryError as error:
            # Keep validated metadata so Studio can recheck RAM without reading the disk again.
            return Entry(path, "No room", str(error), model, before)
    except MemoryError:
        return Entry(path, "Review", "Not enough RAM to inspect the model header.")
    except (OSError, ValueError, TypeError, OverflowError, struct.error) as exc:
        return Entry(path, "Review", str(exc)[:160])
    plan["weight_bytes"] = model["size_bytes"]
    profile = policy
    if policy == "auto":
        if not device.native:
            profile = "worker"
        elif battery:
            profile = "eco"
        elif device.metal and direct.needs_compact(plan):
            profile = "compact"
        else:
            profile = "adaptive"
    n = plan["context"]
    if n < requested:
        status = "Reduced"
        detail = "Model context limit." if n == model["shape"]["context_max"] else "Reduced to fit available memory."
    else:
        status = "Fits"
        detail = "Requested context fits the current memory estimate."
    return Entry(path, status, detail, model, before, n, plan["estimated_bytes"], profile)

def locations(downloads):
    home=Path.home()
    roots=[downloads, home/"Models",home/"Downloads",home/"Documents",home/"Desktop",
           home/".lmstudio/models",home/".cache/lm-studio/models",home/".cache/huggingface/hub",
           home/".ollama/models/blobs",home/"Library/Application Support/nomic.ai/GPT4All"]
    for key in ("OLLAMA_MODELS","HF_HUB_CACHE"):
        if os.getenv(key):roots.append(Path(os.environ[key]))
    return [path for path in roots if path.is_dir()]


def candidates(roots,recursive,cancel,stats,progress):
    pending=deque((p,p) for p in roots)
    visited=set()
    while pending:
        if cancel and cancel.is_set():raise InterruptedError("Scan cancelled.")
        root,folder=pending.popleft()
        if folder in visited:continue
        visited.add(folder)
        if folder.is_file():
            yield folder
            continue
        if progress and len(visited)%128==1:progress(len(visited))
        try:
            with os.scandir(folder) as files:
                for item in files:
                    if cancel and cancel.is_set():raise InterruptedError("Scan cancelled.")
                    if item.name.startswith("."):continue
                    try:
                        if recursive and item.is_dir(follow_symlinks=False):
                            if len(visited)+len(pending)<50000:
                                pending.append((root,Path(item.path)))
                            else:stats["limited"]=True
                            continue
                        path=Path(item.path)
                        if item.name.lower().endswith(".gguf"):
                            if re.match(r"(?:dflash|mtp)[._-]", item.name, re.I):continue
                            if re.search(r"-[0-9]{5}-of-[0-9]{5}\.gguf$",item.name,re.I) and "-00001-of-" not in item.name:
                                continue
                            if item.is_file(follow_symlinks=False):
                                yield path
                            elif recursive and item.is_symlink():
                                # Hugging Face snapshots point to blobs in the same cache.
                                target=path.resolve(strict=True)
                                if target.is_relative_to(root) and target.is_file():yield target
                        elif (recursive and folder.name=="blobs" and re.fullmatch("sha256-[0-9a-f]{64}",item.name)
                              and item.is_file(follow_symlinks=False)):
                            with path.open("rb") as f:magic=f.read(4)
                            if magic==b"GGUF":yield path
                    except (OSError,RuntimeError):
                        stats["skipped"]+=1
        except InterruptedError:raise
        except OSError:
            if len(roots)==1 and folder==root:raise
            stats["skipped"]+=1


def scan(folder, requested=8192, policy="auto", cancel=None, *, recursive=False, progress=None, mapped_cpu=False):
    if requested < 512:
        raise ValueError("Choose at least 512 context tokens.")
    roots=folder if isinstance(folder,(list,tuple)) else [folder]
    resolved=[Path(p).expanduser().resolve(strict=True) for p in roots]
    memory = pc.available()
    battery = power_source.read()
    try:
        worker = portable.locate_worker(pc.WORKER)
        device = backend.detect(worker == pc.WORKER and pc.GATEWAY.is_file())
        warning = ""
    except (ValueError, OSError) as exc:
        device = backend.detect(False)
        warning = str(exc)
        if isinstance(exc,OSError):
            try:
                if portable.cpu_worker() is not None:
                    warning = ""
            except (ValueError,OSError):
                pass
    entries = []
    paths = []
    stats=dict(limited=False,skipped=0)
    seen=set()
    for path in candidates(resolved,recursive,cancel,stats,progress):
        try:
            key=fingerprint(path)[:2]
            if key[1] and key in seen:continue
            if len(entries)+len(paths)>=LIMIT:
                stats["limited"]=True
                break
            seen.add(key)
            paths.append(path)
        except OSError:
            stats["skipped"]+=1

    def inspect(path):
        if cancel and cancel.is_set():
            raise InterruptedError("Scan cancelled.")
        return assess(path, memory, requested, device, battery, policy, mapped_cpu)

    # Array scans execute outside the GIL in the optional native reader.
    # Avoid competing with the user on battery or memory-constrained devices.
    if len(paths)>1 and not battery and policy!="eco" and memory>=4<<30 and (os.cpu_count() or 1)>1:
        with ThreadPoolExecutor(max_workers=min(3,len(paths))) as pool:
            entries.extend(pool.map(inspect,paths))
    else:
        entries.extend(map(inspect,paths))
    # Prefer requested context, then lower estimated memory. Never infer quality.
    entries.sort(key=lambda x: (-x.context, x.estimated, x.path.name.casefold()))
    info = dict(system=platform.system(), cpu=platform.machine(), backend=device.target,
                available_mib=memory//pc.M, power={True:"battery", False:"AC", None:"unknown"}[battery],
                **stats, warning=warning, requested=requested,
                suggested=entries[0].path.name if entries and entries[0].context else None)
    return info, entries
