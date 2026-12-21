"""Bounded reader for single-file GGUF chat models on hosts without the registry utility."""
import re
import geometry, fast_header
import os, struct, mmap, subprocess
from pathlib import Path

def locate_worker(bundled):
    chosen=os.environ.get("LLMARIO_LOCAL_WORKER")
    if chosen:
        path=Path(chosen).expanduser()
        if not path.is_absolute():raise ValueError("LLMARIO_LOCAL_WORKER must be an absolute path")
        return path.resolve(strict=True)
    if bundled.is_file():return bundled
    if os.name=="nt":
        installed=Path(__file__).resolve().parent/"windows-cpu/llama-server.exe"
        if installed.is_file():return installed
    if os.name=="nt":
        raise FileNotFoundError("See WINDOWS.md to install a CPU worker or set LLMARIO_LOCAL_WORKER to a trusted llama-server.exe.")
    raise FileNotFoundError("No compatible worker found. Set LLMARIO_LOCAL_WORKER to the absolute path of a trusted llama-server.")

def capabilities(worker):
    probe=subprocess.run([str(worker),"--help"],capture_output=True,timeout=30,creationflags=subprocess.CREATE_NO_WINDOW if os.name=="nt" else 0)
    text=(probe.stdout+probe.stderr).decode(errors="replace")
    required=["--api-key-file","--no-webui","--jinja","--cache-ram","--ctx-checkpoints","--flash-attn","--no-warmup","--cache-reuse","--ubatch-size"]
    missing=[flag for flag in required if flag not in text]
    if probe.returncode or missing:raise ValueError("Incompatible server options "+", ".join(missing))
    return text

def template_controls(raw):
    """Look for explicit template switches. Never execute or retain the template."""
    controls=dict(toggle=bool(re.search(rb"\benable_thinking\b",raw)),
                effort=bool(re.search(rb"\breasoning_effort\b",raw)),
                inline=b"<think>" in raw and b"</think>" in raw)

    if not any(controls.values()) and b"<|im_start|>" in raw and b"<|im_end|>" in raw:
        controls["chatml"]=True
    return controls

def _fields(path, *, inspect_output=False):
    path=path.resolve(strict=True)
    size=path.stat().st_size
    cached=path.parent.name=="blobs" and re.fullmatch(r"(?:sha256-)?[a-f0-9]{64}",path.name)
    if not path.is_file() or (path.suffix.lower()!=".gguf" and not cached):
        raise ValueError("Choose a GGUF chat model")
    ceiling=min(size,256<<20)
    if size<24:raise ValueError("Truncated GGUF header")
    with path.open("rb") as stream, mmap.mmap(stream.fileno(),ceiling,access=mmap.ACCESS_COPY if fast_header.reader() else mmap.ACCESS_READ) as f:
        return _read_fields(f,ceiling,cached,inspect_output)


def _read_fields(f,ceiling,cached=False,inspect_output=False,*,prefix=False,file_size=None):
    if isinstance(f,mmap.mmap):file_size=f.size()
    fields={}
    controls={}
    types={0:"B",1:"b",2:"H",3:"h",4:"I",5:"i",6:"f",7:"?",10:"Q",11:"q",12:"d"}
    def take(n,skip=False):
        if n>ceiling-f.tell():raise ValueError("Invalid or oversized GGUF header")
        if skip:
            f.seek(n,1)
            return
        b=f.read(n)
        if len(b)!=n:raise ValueError("Truncated GGUF file")
        return b
    def read(fmt):
        return struct.unpack("<"+fmt,take(struct.calcsize("<"+fmt)))[0]
    def string():
        n=read("Q")
        if n>4096:raise ValueError("Oversized identifier")
        return take(n).decode("utf8")
    if take(4)!=b"GGUF" or read("I") not in (2,3):raise ValueError("Invalid GGUF")
    tensor_count=read("Q")
    if not tensor_count:raise ValueError("Invalid GGUF")
    count=read("Q")
    if count>100000:raise ValueError("Too many metadata entries")
    for _ in range(count):
        k=string()
        if prefix and k.startswith("tokenizer."):break
        t=read("I")
        if t in types:fields[k]=read(types[t])
        elif t==8:
            if k=="general.architecture":fields[k]=string()
            else:
                n=read("Q")
                if k=="general.name" and cached and n<=256:
                    fields[k]=" ".join(take(n).decode("utf8","replace").split())
                    continue
                if k=="tokenizer.chat_template":
                    fields[k]=bool(n)
                    if n<=1<<20:
                        controls=template_controls(take(n))
                        continue
                take(n,True)
        elif t==9:
            typ,n=read("I"),read("Q")
            if typ in types and k.endswith(geometry.ARRAY_KEYS) and 0<n<=8192:
                fields[k]=[read(types[typ]) for _ in range(n)]
            elif typ in types:take(n*struct.calcsize("<"+types[typ]),True)
            elif prefix and typ==8:
                for _ in range(n):take(read("Q"),True)
            elif typ==8 and n<=2000000:
                fast_header.skip(f,n)
            else:raise ValueError("Unsupported GGUF metadata array")
        else:raise ValueError("Unsupported GGUF metadata type")
    # Qwen4 can keep a large per-layer embedding on disk. Later shards
    # may have no architecture key. Never infer tensor size from a filename.
    if inspect_output or (not prefix and fields.get("general.architecture") in ("qwen4exp","kimi-linear")):
        # Tuning also uses this directory to find the vocabulary quantization.
        if tensor_count>100000:raise ValueError("Too many tensor descriptors")
        output=embedding=None
        arch=fields.get("general.architecture")
        experts=fields.get(f"{arch}.expert_count")
        used=fields.get(f"{arch}.expert_used_count")
        offsets=[]
        spans=[]
        for _ in range(tensor_count):
            name=string()
            ndim=read("I")
            if not 1<=ndim<=4:raise ValueError("Invalid tensor dimensions")
            shape=[read("Q") for _ in range(ndim)]
            kind=read("I")
            offset=read("Q")
            # Only count complete, block-aligned expert matrices with known GGML layouts.
            offsets.append(offset)
            # Bytes per 256 weights: Q4/5/6_K, IQ3_XXS, IQ3_S, IQ2_S, IQ4_XS.
            block={12:144,13:176,14:210,18:98,21:110,22:82,23:136}.get(kind)
            if (geometry.positive(experts) and geometry.positive(used) and used<experts
                    and block and ndim==3 and shape[2]==experts and all(shape) and shape[0]%256==0
                    and re.fullmatch(r"blk[.]\d+[.]ffn_(gate|up|down)_exps[.]weight",name)):
                spans.append((offset,offset+shape[0]//256*shape[1]*experts*block))
            if (name=="per_layer_token_embd.weight" and ndim==2 and kind==20
                    and shape[0]%32==0 and file_size is not None):
                # IQ4_NL packs 32 elements into 18 bytes. Only credit a
                # complete final tensor above the engine's auto lazy limit.
                fields["_table"]=(offset,shape[0]//32*18*shape[1])
            if name=="output.weight":output=(kind,shape)
            if name=="token_embd.weight":embedding=(kind,shape)
        if spans and file_size:
            # Verify each credited span against the next tensor or the end
            # of this shard. Never include the separate lazy embedding.
            alignment=fields.get("general.alignment",32)
            if geometry.positive(alignment) and len(set(offsets))==len(offsets):
                data_start=(f.tell()+alignment-1)//alignment*alignment
                offsets.sort()
                ends=dict(zip(offsets,offsets[1:]+[file_size-data_start]))
                spans=[(a,b) for a,b in spans if b==ends[a] and b<=file_size-data_start]
            else:
                spans=[]
            if spans:
                # CPU mmap only. Charge at least a quarter of the expert bank
                # or eight disjoint token selections, plus all other weights.
                resident=min(experts,max((experts+3)//4,8*used))
                fields["_pageable"]=sum(end-start for start,end in spans)*(experts-resident)//experts
        if "_table" in fields:
            offset,length=fields.pop("_table")
            if length>4<<30 and ((f.tell()+31)//32*32)+offset+length==file_size:
                fields["_lazy_bytes"]=length
        if inspect_output:fields["_projection"]=output or embedding
    fields["_controls"]=controls
    return fields

def metadata(path):
    path=path.resolve(strict=True)
    fields=_fields(path)
    files=[dict(name=path.name)]
    size=path.stat().st_size
    count=fields.get("split.count",1)
    lazy=fields.get("_lazy_bytes",0)
    # llama-gguf-split --merge clears split.count but retains split.no.
    if type(count) is int and count==0 and fields.get("split.no")==0:
        count=1
    if type(count) is not int or not 1<=count<=128:
        raise ValueError("Unsupported GGUF part count")
    if count>1:
        match=re.fullmatch(r"(.+)-00001-of-(\d{5})[.]gguf",path.name)
        if not match or int(match[2])!=count or fields.get("split.no")!=0:
            raise ValueError("Open the first numbered GGUF part.")
        for i in range(1,count):
            part=path.with_name(f"{match[1]}-{i+1:05d}-of-{count:05d}.gguf")
            if part.is_symlink() or not part.is_file():
                raise ValueError("Missing local GGUF part "+part.name)
            extra=_fields(part,inspect_output=True) if fields.get("general.architecture")=="qwen4exp" else _fields(part)
            lazy+=extra.get("_lazy_bytes",0)
            if (extra.get("split.no")!=i or extra.get("split.count")!=count or
                extra.get("split.tensors.count")!=fields.get("split.tensors.count")):
                raise ValueError("Mismatched GGUF part "+part.name)
            size+=part.stat().st_size
            files.append(dict(name=part.name))
    if not fields.get("tokenizer.chat_template"):raise ValueError("No embedded chat template")
    arch=fields.get("general.architecture")
    if not arch:raise ValueError("Missing architecture")
    get=lambda key: fields.get(arch+"."+key,0)
    shape=geometry.shape(get)
    dense=not any(get(key) for key in ("expert_count","ssm.state_size","attention.recurrent_layers",
                                       "attention.sliding_window","attention.indexer.key_length"))
    return dict(path=str(path),files=files,format="gguf",size_bytes=size,architecture=arch,shape=shape,
                **({"display_name":fields["general.name"]} if isinstance(fields.get("general.name"),str) else {}),
                **({"on_demand_bytes":lazy} if arch=="qwen4exp" and lazy else {}),
                **({"pageable_expert_bytes":fields["_pageable"]} if arch in ("kimi-linear","qwen4exp") and fields.get("_pageable") else {}),
                controls=fields.get("_controls",{}),dense_attention=dense)

def cpu_worker():
    """An optional, explicitly trusted second binary for driver failures."""
    chosen=os.environ.get("LLMARIO_CPU_WORKER")
    if not chosen:
        return None
    path=Path(chosen).expanduser()
    if not path.is_absolute():
        raise ValueError("LLMARIO_CPU_WORKER must be an absolute path")
    return path.resolve(strict=True)
