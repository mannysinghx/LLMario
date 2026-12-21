"""Public Hugging Face GGUF discovery shared by the desktop and CLI."""
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile
import threading
import time
from urllib.parse import quote, urlencode
from urllib.error import HTTPError

import geometry
import model_fetch
import model_storage
import personal as pc
import portable

BASE="https://huggingface.co"
SPLIT=re.compile(r"(.+)-(\d{5})-of-(\d{5})\.gguf$",re.I)
QUANT=re.compile(r"(?<![a-z0-9])((?:UD-)?(?:I?Q|TQ|UQ)[0-9]+(?:_[A-Z0-9]+)*|BF16|F(?:32|16)|MXFP4|NVFP4|FP(?:16|8|4))(?![a-z0-9])",re.I)


def repo_id(value):
    parts=value.split("/")
    if len(parts)>2 or not all(re.fullmatch(r"[\w-][\w.-]{0,95}",p,re.ASCII) and ".." not in p for p in parts):
        raise ValueError("Enter a Hugging Face repository such as Qwen/Qwen2.5-0.5B-Instruct-GGUF.")
    return value


def api(path):
    limit=12<<20
    try:
        with model_fetch.connect(BASE+"/api/models"+path) as response:
            data=response.read(limit+1)
    except HTTPError as exc:
        if exc.code in (401,403,404):raise ValueError("Repository unavailable. Choose a public, unrestricted model.") from exc
        if exc.code==429:raise ValueError("Hugging Face rate limit reached. Try again later.") from exc
        raise
    if len(data)>limit:raise ValueError("Repository listing too large.")
    return json.loads(data)


def search(term):
    term=term.strip()
    if len(term)>200:raise ValueError("Enter a model name of up to 200 characters.")
    query=dict(filter="gguf",sort="downloads",direction=-1,limit=40)
    if term:query["search"]=term
    data=api("?"+urlencode(query))
    if not isinstance(data,list):raise ValueError("Unexpected model search response.")
    rows=[]
    for entry in data:
        if not isinstance(entry,dict) or entry.get("private") or entry.get("gated") or entry.get("disabled"):continue
        try:name=repo_id(str(entry.get("id") or entry["modelId"]))
        except (ValueError,KeyError):continue
        rows.append(name)
    if not rows and len(term.split())>1:
        return search("-".join(term.split()))
    return rows


@dataclass(frozen=True)
class Part:
    name:str
    url:str
    size:int
    digest:str


@dataclass(frozen=True)
class Variant:
    quant:str
    parts:tuple
    @property
    def size(self):return sum(part.size for part in self.parts)
    @property
    def name(self):return self.parts[0].name

    def summary(self,shape,context,lazy=0):
        # The minimum excludes the KV cache when geometry is unavailable.
        n=min(context,shape["context_max"]) if shape else context
        model=dict(size_bytes=self.size,shape=shape)
        if lazy:model.update(architecture="qwen4exp",on_demand_bytes=lazy)
        memory=pc.admission(model,n) if shape else (pc.runtime_bytes(self.size)*5+3)//4
        return dict(file=self.name,quant=self.quant,parts=len(self.parts),download_bytes=self.size,
                    available_ram_bytes=memory,context=n,minimum_only=not bool(shape),
                    checksums=all(bool(p.digest) for p in self.parts))


def variants(repo,meta):
    revision=meta.get("sha","")
    if not re.fullmatch("[a-f0-9]{40,64}",revision):raise ValueError("Missing repository revision.")
    groups={}
    for row in meta.get("siblings",[]):
        name=row.get("rfilename","")
        if not name.lower().endswith(".gguf") or any(p in ("",".","..") for p in name.split("/")):continue
        if re.search(r"(^|[/._-])(mmproj|imatrix|projector|vocab|mtp|dflash|patch|lora|adapter)([._/-]|$)",name,re.I):continue
        lfs=row.get("lfs") or {}
        size=row.get("size") or lfs.get("size")
        digest=lfs.get("sha256","")
        if type(size)!=int or size<24 or not re.fullmatch(r"(?:[a-f0-9]{64})?",digest):continue
        url=f"{BASE}/{repo}/resolve/{revision}/{quote(name)}"
        try:model_fetch.filename(url,part=True)
        except ValueError:continue
        m=SPLIT.fullmatch(name)
        key,index,count=(m[1],int(m[2]),int(m[3])) if m else (name,1,1)
        if 1<=index<=count<=128:
            groups.setdefault((key,count),{})[index]=Part(name,url,size,digest)
    options=[]
    for (key,count),parts in groups.items():
        if len(parts)!=count:continue
        matches=QUANT.findall(key)
        options.append(Variant(matches[-1].upper() if matches else "Unknown",
                               tuple(parts[i] for i in range(1,count+1))))
    return sorted(options,key=lambda v:(v.size,v.name))


def abliterated_search(term):
    words=re.sub(r"(?i)(?<![a-z0-9])abliterated(?![a-z0-9])"," ",term)
    query=" ".join(words.strip(" -_").split()+["abliterated"])
    return [repo for repo in search(query) if "abliterated" in repo.split("/")[-1].lower()]


def listing(repo,context,revision="main",file=None):
    repo=repo_id(repo.strip())
    if context<512:raise ValueError("Choose at least 512 context tokens.")
    if revision!="main" and not re.fullmatch("[a-f0-9]{40,64}",revision):
        raise ValueError("Invalid repository revision.")
    suffix="" if revision=="main" else "/revision/"+revision
    meta=api("/"+repo+suffix+"?blobs=true")
    if not isinstance(meta,dict) or meta.get("gated") or meta.get("private"):
        raise ValueError("Choose a public, unrestricted repository.")
    if revision!="main" and meta.get("sha")!=revision:
        raise ValueError("Hugging Face returned a different revision.")
    choices=variants(repo,meta)
    if file:
        choices=[v for v in choices if any(part.name==file for part in v.parts)]
        if not choices:raise ValueError("This file is unavailable or is not part of a complete GGUF model.")
    if not choices:raise ValueError("No complete GGUF models with published sizes found.")
    shape=None
    try:
        with model_fetch.connect(choices[0].parts[0].url,prefix=True) as stream:
            data=stream.read(65536)
        fields=portable._read_fields(io.BytesIO(data),len(data),prefix=True)
        arch=fields["general.architecture"]
        shape=geometry.shape(lambda key:fields.get(arch+"."+key,0))
    except (OSError,ValueError,TypeError,KeyError,OverflowError):
        pass
    # Several quantizations share an identical second shard. Probe its
    # descriptor once and apply the estimate only to matching published hashes.
    table={}
    if shape and arch=="qwen4exp" and len(choices[0].parts)==2:
        last=choices[0].parts[-1]
        if last.digest and last.size>4<<30:
            try:
                with model_fetch.connect(last.url,prefix=True) as stream:
                    data=stream.read(65536)
                extra=portable._read_fields(io.BytesIO(data),len(data),inspect_output=True,file_size=last.size)
                if extra.get("split.no")==1 and extra.get("split.count")==2:
                    table[(last.digest,last.size)]=extra.get("_lazy_bytes",0)
            except (OSError,ValueError,TypeError,OverflowError):
                pass
    return [(v,v.summary(shape,context,table.get((v.parts[-1].digest,v.parts[-1].size),0)
                         if len(v.parts)==2 else 0)) for v in choices]


def select(rows,value,by_file=False):
    matches=[v for v,_ in rows if (v.name==value if by_file else v.quant.casefold()==value.casefold())]
    if len(matches)!=1:raise ValueError("Quantization or file missing or ambiguous. Use --hf-files and select one exact --hf-file.")
    return matches[0]


def studio_folder(repo,variant,folder):
    """Separate community derivatives that reuse the original model filenames."""
    owner,_,name=repo_id(repo).partition("/")
    if "abliterated" in name.lower() and "abliterated" not in Path(variant.name).name.lower():
        subdir=owner+"--"+name
        if folder.name!=subdir:
            folder=folder/subdir
        if folder.is_symlink():raise ValueError("Choose a model folder without a linked subdirectory.")
    return folder


def existing_files(variant,folder):
    """Find a complete candidate set. The caller must verify hashes before reuse."""
    folders=[folder]
    if len(variant.parts)>1:
        folders.append(folder/(Path(variant.name).stem+".parts"))
    for root in folders:
        if root.is_symlink():continue
        targets=[root/Path(p.name).name for p in variant.parts]
        if all(p.digest and not f.is_symlink() and f.is_file() and f.stat().st_size==p.size
               for f,p in zip(targets,variant.parts)):
            return targets
    return []


def fetch(variant,folder,stop,progress):
    folder=Path(folder).expanduser()
    folder.mkdir(parents=True,exist_ok=True)
    targets=existing_files(variant,folder)
    if targets:
        done=last=0
        for f,p in zip(targets,variant.parts):
            digest=hashlib.sha256()
            with f.open("rb") as stream:
                while chunk:=stream.read(4*1024*1024):
                    if stop.is_set():raise InterruptedError("Verification cancelled.")
                    digest.update(chunk)
                    done+=len(chunk)
                    if time.monotonic()-last>=.15 or done==variant.size:
                        progress(done,variant.size)
                        last=time.monotonic()
            if digest.hexdigest()!=p.digest:
                raise FileExistsError("Local file failed verification. Choose another folder.")
        portable.metadata(targets[0])
        return targets[0].resolve()
    if len(variant.parts)==1:
        p=variant.parts[0]
        return model_fetch.download(p.url,folder,p.digest,stop,progress,expected=p.size)
    if shutil.disk_usage(folder).free<variant.size+16*1024**2:
        raise ValueError("Insufficient space for all model parts.")
    name=Path(variant.name).name
    destination=folder/(name[:-5]+".parts")
    if destination.exists():raise FileExistsError("Model folder already exists. Choose another destination.")
    with tempfile.TemporaryDirectory(dir=folder,prefix=".llmario-set-") as tmp:
        offset=0
        for p in variant.parts:
            model_fetch.download(p.url,tmp,p.digest,stop,lambda n,_:progress(offset+n,variant.size),
                                 expected=p.size,part=True)
            offset+=p.size
        portable.metadata(Path(tmp)/name)
        if stop.is_set():raise InterruptedError("Download cancelled.")
        destination.mkdir()
        # Publish the first shard last so partial sets are never offered for loading.
        published=[]
        try:
            for p in reversed(variant.parts):
                target=destination/Path(p.name).name
                model_fetch.publish(Path(tmp)/target.name,target)
                published.append(target)
        except BaseException:
            for path in published:path.unlink(missing_ok=True)
            destination.rmdir()
            raise
    return destination/name


def arguments(parser,checks):
    checks.add_argument("--hf-search",metavar="TEXT",help="search public Hugging Face GGUF repositories")
    checks.add_argument("--hf-files",metavar="REPO",help="list quantizations, sizes and available RAM requirements as JSON")
    parser.add_argument("--hf-download",metavar="REPO",help="download a selected GGUF, optionally with --ask, --batch or --chat")
    choice=parser.add_mutually_exclusive_group()
    choice.add_argument("--quant",metavar="TYPE",help="one unique quantization such as Q4_K_M")
    choice.add_argument("--hf-file",metavar="PATH",help="exact repository filename or first shard from --hf-files")
    parser.add_argument("--models-dir",type=Path,help="destination for --hf-download")
    checks.add_argument("--chat",action="store_true",help="open an interactive local conversation")


def cli(args,state):
    if not (args.hf_search is not None or args.hf_files is not None or args.hf_download is not None):
        if args.quant or args.hf_file or args.models_dir:raise ValueError("Use download options with --hf-download.")
        return False
    if args.model:raise ValueError("Use either a local path or a Hugging Face command.")
    if args.hf_download is None:
        if args.quant or args.hf_file or args.models_dir:raise ValueError("Use download options with --hf-download.")
        result=search(args.hf_search) if args.hf_search is not None else [s for _,s in listing(args.hf_files,args.context)]
        print(json.dumps(result,indent=2))
        return True
    if any(getattr(args,key,None) for key in ("hf_search","hf_files","doctor","self_test","validate_device",
                                               "check_kv","compare","discover","tune_generation")):
        raise ValueError("Use --hf-download alone or with --ask, --batch or --chat.")
    if not (args.quant or args.hf_file):raise ValueError("Select --quant or --hf-file from --hf-files.")
    variant=select(listing(args.hf_download,args.context),args.hf_file or args.quant,bool(args.hf_file))
    def show(n,total):
        print(f"\r{n/2**20:,.1f} / {total/2**20:,.1f} MiB",file=sys.stderr,end="",flush=True)
    folder=model_storage.destination(args.models_dir or model_storage.default(state/"models"))
    path=fetch(variant,folder,threading.Event(),show)
    print(file=sys.stderr)
    if args.ask or args.batch or args.chat:
        print(f"Model ready at {path}",file=sys.stderr)
        args.model=path
        return False
    print(path)
    return True
