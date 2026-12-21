"""Optional local paired generation qualification. No user history is examined."""
import hashlib
import math
import json
import os
from pathlib import Path
import platform
import struct
import tempfile
import time
from types import SimpleNamespace

import calibration
import tuning

PROMPTS=(
    "Write about 120 words explaining to a new gardener how to care for balcony herbs through a hot summer.",
    "Write a 210-word museum guide to an imaginary exhibit about the history of handwritten letters.",
)


def candidate(cmd,plan):
    compact = (plan.get("profile") == "compact" and plan.get("compact_fit")
               and plan.get("loading") == "mapped-compact"
               and plan.get("backend") == plan.get("route") == "metal"
               and plan.get("buffer_budget_bytes",0) >= 1 << 30)
    if ((plan.get("profile")!="adaptive" and not compact) or plan.get("fallback") or plan.get("reduced")
            or plan.get("kv")!="default" or plan.get("foreground")):
        return None
    if plan.get("selection")=="worker" and plan.get("backend")=="external":
        if not plan.get("worker_threads") or plan.get("route") in (None,"worker"):return None
        count=int(cmd[cmd.index("--threads")+1])
        if count<3:return None
        # Test one fewer CPU thread, or a small host pool for GPU submission.
        n=count-1 if plan["route"]=="cpu" else min(4,count-1)
        return "cpu-"+str(n)
    if (plan.get("selection")!="guarded"
            or not plan.get("explicit_fit")):
        return None
    if plan["backend"]=="metal" and plan["route"]=="metal":
        return "sg4" if plan.get("mv_layout")!="sg4" else "sg1"
    if plan["backend"] in ("cpu-arm","cpu-x64") and plan["route"]=="cpu":
        count=int(cmd[cmd.index("--threads")+1])
        if count>=3:return "cpu-"+str(count-1)
    return None


def option_for(cmd,plan,model):
    default=candidate(cmd,plan)
    if not default or plan["backend"]!="metal":
        return default
    if plan.get("lanes_capable") and plan.get("weight_bytes",0)>=4 << 30:
        quant=str(model.get("quantization","")).upper()
        if not quant and model.get("format")=="gguf" and model.get("path"):
            import portable
            if portable._fields(Path(model["path"])).get("general.file_type") in (14,15):
                quant="Q4_K"
        if quant.startswith("Q4_K"):
            return "byte-lanes"
    if plan.get("growing_capable") and plan.get("weight_bytes",0)>=4 << 30:
        return "grow-chunks"
    if plan.get("shared_logits_capable") and plan.get("profile")=="adaptive" and plan.get("weight_bytes",0)>=4 << 30:
        return "shared-logits"
    width=model.get("shape",{}).get("hidden_size")
    quantized=str(model.get("quantization","")).upper().startswith("Q4_K")
    inspect_output=(plan.get("q6_capable") and plan.get("weight_bytes",0)>=4 << 30)
    if (inspect_output or width is None) and model.get("format")=="gguf" and model.get("path"):
        # Fast desktop registrations omit model width and quantization.
        # Read just the bounded header during tuning or profile lookup.
        import portable
        fields=portable._fields(Path(model["path"]),inspect_output=bool(inspect_output))
        if inspect_output and fields.get("_projection"):
            kind,shape=fields["_projection"]
            if (kind==14 and len(shape)==2 and shape[0]>0 and shape[0]%256==0
                    and shape[1]>0 and shape[1]%8==0):
                return "q6-bytes"
        width=fields.get(fields.get("general.architecture","")+".embedding_length")
        quantized=fields.get("general.file_type") in (14,15)
    if (quantized and plan.get("pair_load_capable") and plan.get("profile")=="adaptive"
            and plan.get("weight_bytes",0)>=4 << 30):
        return "pair-load"
    if quantized and plan.get("vector_capable") and plan.get("weight_bytes",0) >= 4 << 30:
        return "vector-k"
    if plan.get("profile") == "compact":
        # Preserve mapped loading, prompt batch and the existing memory cap.
        return "sg1" if plan.get("mv_layout") != "sg1" else None
    if (plan.get("row_capable") and plan.get("mv_layout") == "sg1"
            and plan.get("weight_bytes",0) > 4 << 30):
        return "native-grouping"
    if quantized and plan.get("row_capable") and isinstance(width,int) and 0 < width <= 3072:
        return "row1-k"
    if quantized and plan.get("packed_capable"):
        return "packed-k"
    if width in (4096,12288) and quantized:
        return "fixed-k"
    return default


def identity(cmd,plan,model,worker,option=None):
    path=Path(model["path"])
    files=[calibration.stamp(path.parent/f["name"]) for f in model["files"]]
    values=[11,plan.get('plain_chatml',False),plan.get("joined_prefill"),plan.get("profile"),plan.get("metal_chunk"),plan.get("backend"),plan.get("device_name"),platform.platform(),platform.machine(),tuning.hardware(),calibration.stamp(worker),
            files,plan["route"],plan["context"],plan.get("cache_profile"),
            [cmd[cmd.index(flag)+1] for flag in ("--threads","--threads-batch","--ubatch-size")],
            option or option_for(cmd,plan,model),plan.get("mv_layout")]
    return hashlib.sha256(json.dumps(values).encode()).hexdigest()


def configure(cmd,plan,model,worker,state,trial=None):
    folder=state/"decode-profiles"
    if trial is None and not folder.is_dir():return
    try:
        option=option_for(cmd,plan,model)
        if not option:return
        key=identity(cmd,plan,model,worker,option)
        path=folder/(key+".json")
        if trial is None:
            if not 0<=time.time()-path.stat().st_mtime<30*86400:return
            record=json.loads(path.read_text())
            if record!={"choice":option,"verified":True}:return
        else:
            plan.update(decode_key=key,decode_option=option)
            if not trial:return
        if option.startswith("cpu-"):
            cmd[cmd.index("--threads")+1]=option[4:]
        elif option == "native-grouping":
            plan.pop("mv_layout",None)
        elif option not in ("fixed-k","packed-k","row1-k","vector-k","shared-logits","pair-load","q6-bytes","grow-chunks","byte-lanes"):plan["mv_layout"]=option
        plan["qualified_decode"]=option
    except (ValueError,OSError,KeyError,TypeError,OverflowError,struct.error):
        return


class Delivery:
    """Record only monotonic times and character counts for synthetic trials."""
    def __init__(self):
        self.points=[]
        self.length=0

    def __call__(self,text):
        if text:
            self.length+=len(text)
            self.points.append((self.length,time.perf_counter()))

    def tail_rate(self):
        if len(self.points)<4:return 0
        start,when=next(p for p in self.points if 4*p[0]>=3*self.length)
        duration=self.points[-1][1]-when
        return (self.length-start)/duration if duration>0 else 0


def sustained_qualified(runs):
    if not qualified(runs):return False
    for base,new in ((runs[0],runs[1]),(runs[3],runs[2])):
        for a,b in zip(base["tasks"],new["tasks"]):
            if not all(math.isfinite(t.get("tail_chars_s",0)) and t.get("tail_chars_s",0)>0 for t in (a,b)):
                return False
            if b["tail_chars_s"]<a["tail_chars_s"]:return False
    return True


def qualified(runs):
    if len(runs)!=4 or [r["trial"] for r in runs]!=[False,True,True,False]:return False
    for base,new in ((runs[0],runs[1]),(runs[3],runs[2])):
        if not all(math.isfinite(r["total"]) and r["total"]>0 for r in (base,new)):return False
        if new["total"]>base["total"]*.98:return False
        if len(base["tasks"])!=2 or len(new["tasks"])!=2:return False
        for a,b in zip(base["tasks"],new["tasks"]):
            if not all(math.isfinite(r["tps"]) and r["tps"]>0 for r in (a,b)):return False
            if (a["tokens"]<96 or a["tokens"]!=b["tokens"] or a["text"]!=b["text"]
                    or b["tps"]<1.03*a["tps"]):return False
    return True


class Usage:
    path=True
    def observe(self,prompt,cached,tokens,first,elapsed,stop):
        if stop!="stop" or not first or not tokens or tokens<2 or elapsed<=first:
            raise ValueError("Missing generation timing or incomplete answer.")
        self.tokens=tokens
        self.tps=(tokens-1)/(elapsed-first)


def qualify(args,state):
    import desktop
    if not args.model or args.power!="auto" or args.mode not in ("auto",None) or args.model_defaults or args.foreground or args.thinking!="auto":
        raise ValueError("Choose a model and use Auto settings for generation tuning.")
    state.mkdir(parents=True,exist_ok=True)
    runs=[]
    key=None
    for trial in [False,True,True,False]:
        options=SimpleNamespace(**vars(args))
        options.decode_trial=trial
        with tempfile.TemporaryDirectory(dir=state) as tmp:
            start=time.perf_counter()
            with desktop.session(options,Path(tmp)) as (endpoint,model,plan,mode,_):
                if not plan.get("decode_key") or (key and key!=plan["decode_key"]):
                    raise ValueError("Generation tuning requires a stable supported CPU or accelerator route.")
                key=plan["decode_key"]
                tasks=[]
                prompts=PROMPTS if plan["decode_option"] in ("fixed-k","packed-k") else (
                    PROMPTS[0],PROMPTS[1].replace("210-word","120-word"))
                long_run = plan["context"] >= 4096 and model["size_bytes"] >= 4 << 30
                if long_run:
                    prompts = ("Write a detailed 700-word guide to planning and maintaining a community garden. "
                               "Cover site selection, budgets, seasonal work and volunteer coordination.", PROMPTS[0])
                warm_trial=long_run and plan["decode_option"] in ("grow-chunks","byte-lanes")
                if warm_trial:
                    prompts=(prompts[0],"Write a detailed 700-word guide to organizing a local history exhibition. "
                             "Cover research, funding, volunteer training, accessibility and preservation.")
                for index,prompt in enumerate(prompts):
                    sustained=long_run and (not index or warm_trial)
                    endpoint.meter=Usage()
                    delivery=Delivery()
                    response=desktop.reply(endpoint,[],prompt,emit=delivery,guard=True,
                                           guard_limit=2048 if sustained else 512)
                    if sustained and endpoint.meter.tokens < 768:
                        raise ValueError("Long generation trial ended before 768 tokens.")
                    tasks.append(dict(text=hashlib.sha256(response[-1]["content"].encode()).hexdigest(),
                                      tokens=endpoint.meter.tokens,tps=endpoint.meter.tps,tail_chars_s=delivery.tail_rate()))
                runs.append(dict(trial=trial,total=time.perf_counter()-start,tasks=tasks))
                if plan["decode_option"]=="byte-lanes":
                    active=any("LLMario byte lane Q4_K dispatch selected" in log.read_text(errors="replace")
                               for log in Path(tmp).rglob("startup.log"))
                    if active!=trial:
                        raise ValueError("Q4_K byte lane dispatch could not be verified.")
                    runs[-1]["byte_lanes"]=active
                if plan["decode_option"]=="grow-chunks":
                    active=any("LLMario growing chunks active" in log.read_text(errors="replace")
                               for log in Path(tmp).rglob("startup.log"))
                    if active!=trial:
                        raise ValueError("Growing command buffer dispatch could not be verified.")
                    runs[-1]["growing_chunks"]=active
                if plan["decode_option"]=="q6-bytes":
                    active=any("LLMario Q6_K byte dispatch selected" in log.read_text(errors="replace")
                               for log in Path(tmp).rglob("startup.log"))
                    if active!=trial:
                        raise ValueError("The Q6_K dispatch could not be verified.")
                    runs[-1]["q6_bytes"]=active
                if plan["decode_option"]=="pair-load":
                    active=any("LLMario paired Q4_K dispatch selected" in log.read_text(errors="replace")
                               for log in Path(tmp).rglob("startup.log"))
                    if active!=trial:
                        raise ValueError("The paired Q4_K dispatch could not be verified.")
                    runs[-1]["pair_load"]=active
                if plan["decode_option"]=="shared-logits":
                    # Shared storage can be unavailable even on an admitted Metal route.
                    active=any("shared logits row" in log.read_text(errors="replace")
                               for log in Path(tmp).rglob("startup.log"))
                    if active!=trial:
                        raise ValueError("Could not verify Metal score transfer for this model.")
                    runs[-1]["shared_logits"]=active
            if plan.get("schedule_events"):raise ValueError("Scheduling changed during the trial.")
    passed=sustained_qualified(runs)
    folder=state/"decode-profiles"
    folder.mkdir(exist_ok=True,mode=0o700)
    path=folder/(key+".json")
    if passed:
        with tempfile.NamedTemporaryFile(mode="w",dir=folder,delete=False) as out:
            json.dump(dict(choice=plan["decode_option"],verified=True),out)
        os.replace(out.name,path)
    else:path.unlink(missing_ok=True)
    return dict(option=plan["decode_option"],selected=passed,runs=runs)
