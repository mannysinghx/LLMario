"""Opt-in, device-local qualification of a lower precision KV cache."""
import hashlib,json,os,platform,tempfile,time
from pathlib import Path
from calibration import stamp
import personal as pc

def record(state,model,worker,ctx,profile):
    path=Path(model["path"])
    stamps=[stamp(path.parent/f["name"]) for f in model["files"]]
    signature=[1,platform.platform(),platform.machine(),platform.processor(),os.cpu_count(),stamp(worker),stamps,ctx,profile]
    digest=hashlib.sha256(json.dumps(signature).encode()).hexdigest()
    return Path(state)/("kv-"+digest+".json")

def eligible(model,ctx,options):
    s=model["shape"]
    if ctx<2048 or not s.get("head_dim") or s["head_dim"]%32:return False
    if any(not g.get("head_dim") or g["head_dim"]%32 for g in s.get("kv_groups",[])):return False
    if options is not None and not all(x in options for x in ("--cache-type-k","--cache-type-v","q8_0")):return False
    return True

def worthwhile(model,plan):
    # Estimate only the scalable KV portion. Do not relax admission checks.
    full=pc.estimate(model,plan["context"])-pc.estimate(model,0)
    return full*15//32>=128*pc.M or (full>=64*pc.M and (plan["reduced"] or plan["available_bytes"]-plan["estimated_bytes"]<1024*pc.M))

def approved(path):
    try:
        if not 0<=time.time()-path.stat().st_mtime<30*86400:return False
        data=json.loads(path.read_text())
        return isinstance(data,dict) and data.get("passed") is True and data.get("checks")==6
    except (OSError,ValueError):return False

def configure(cmd,plan,model,state,options,request,probe=None):
    plan["kv"]="default"
    if request=="default" and probe is None:return None
    if not eligible(model,plan["context"],options):
        if probe:raise ValueError("KV check needs a compatible worker, aligned heads and at least 2048 tokens.")
        return None
    path=record(state,model,cmd[0],plan["context"],plan.get("cache_profile",plan.get("profile","base")))
    if probe=="f16":
        path.unlink(missing_ok=True)
        kind="f16"
    elif probe=="q8_0" or (approved(path) and worthwhile(model,plan)):
        kind="q8_0"
    else:return path
    cmd.extend(["--cache-type-k",kind,"--cache-type-v",kind])
    plan["kv"]=kind
    return path

def questions(ctx):
    n=min(320,max(24,(ctx-512)//28))
    rows="".join(f"Order {i+100}. The delivery destination is gate {i+7000}. The operations team has confirmed its arrival.\n" for i in range(n))
    return [
        ("Name the capital of Japan. Only the city.","Tokyo"),
        ("What is 17 plus 25? Give digits only.","42"),
        ("Read these records.\n"+rows+f"Which gate is assigned to order {100+n-3}? Give digits only.",str(7000+n-3)),
        ("Read these records.\n"+rows+"Which gate is assigned to order 106? Give digits only.","7006"),
        ("Explain why a glass of ice water gets wet outside in two short sentences.",None),
        ("Write a polite one-sentence email asking for feedback by Thursday.",None)]

def judge(tasks,baseline,candidate):
    return len(tasks)==len(baseline)==len(candidate)==6 and all(a.strip() and a==b and (ref is None or a.strip()==ref)
           for (_,ref),a,b in zip(tasks,baseline,candidate))

def qualify(args,state,cancel=None,progress=None):
    import desktop
    if args.mode not in (None,"auto") or args.model_defaults or args.power in ("learn","fixed"):
        raise ValueError("Use auto or eco with ordinary direct decoding for the KV check.")
    outputs=[]
    times=[]
    previous=None
    for kind in ("f16","q8_0"):
        if cancel and cancel.is_set():raise desktop.Cancelled()
        with desktop.session(args,state,probe=kind) as (endpoint,model,plan,mode,_):
            path=record(state,model,endpoint.worker,plan["context"],plan.get("cache_profile",plan["profile"]))
            if previous is not None and path!=previous:raise ValueError("Model or runtime plan changed during KV check.")
            previous=path
            tasks=questions(plan["context"])
            answers=[]
            total=0.0
            for prompt,_ in tasks:
                if cancel and cancel.is_set():raise desktop.Cancelled()
                if progress:progress(6*len(outputs)+len(answers)+1)
                start=time.perf_counter()
                reply=desktop.reply(endpoint,[],prompt,emit=lambda _:None,guard=True,cancel=cancel)
                total+=time.perf_counter()-start
                answers.append(reply[-1]["content"])
            outputs.append(answers)
            times.append(total)
    matched=judge(tasks,*outputs)
    passed=matched and times[1]<=times[0]*1.10
    result=dict(passed=passed,quality=matched,seconds=times,checks=len(tasks),identical=sum(a==b for a,b in zip(*outputs)),
                exact=[sum(a.strip()==ref for a,(_,ref) in zip(run,tasks) if ref) for run in outputs],
                context=plan["context"],profile=plan["profile"],worthwhile=worthwhile(model,plan))
    with tempfile.NamedTemporaryFile(mode="w",dir=state,delete=False) as f:json.dump(result,f)
    os.replace(f.name,path)
    return result
