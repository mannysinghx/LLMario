"""Offline check for a writable installation, matching worker and optional GGUF."""
from pathlib import Path
import os
import shutil
import platform
import subprocess
import tempfile

from release_version import VERSION
import devices
import backend
import direct
import personal as pc
import portable, fast_header
import power_source

def inspect(state, model_path=None, context=8192, power="auto",device="auto",low_memory=False,foreground=False,engine="native",chat=True):
    worker=pc.engine_worker(engine)
    if not worker.is_file() or not os.access(worker,os.X_OK):
        raise PermissionError("Worker is not executable. Extract the archive with executable permissions or set LLMARIO_LOCAL_WORKER to a trusted executable.")
    bundled=pc.bundled(worker)
    try:
        options=portable.capabilities(worker)
    except subprocess.TimeoutExpired as error:
        raise RuntimeError("Worker help timed out. Check its architecture and dependencies.") from error
    except OSError as error:
        raise RuntimeError("Cannot run this worker. Check CPU architecture and shared libraries.") from error
    try:
        state.mkdir(exist_ok=True,parents=True,mode=0o700)
        folder=tempfile.TemporaryDirectory(dir=state)
    except OSError as error:
        raise PermissionError("Extract LLMario into a writable folder and retry.") from error
    with folder as tmp:
        source={True:"battery",False:"AC",None:"unknown"}[power_source.read()]
        target=backend.detect(bundled).target
        inventory=(devices.for_launch(worker,None,target,device) if target=="cpu-x64"
                   else devices.inspect(worker,options))
        result=dict(native_header=bool(fast_header.reader()),hardware=inventory.summary(),system=platform.system(),cpu=platform.machine(),
                    worker=backend.detect(bundled).target,source=source,
                    writable=True,worker_help=True,python=platform.python_version(),cpu_budget=direct.threads())
        result.update(available_MiB=pc.available()//pc.M, free_disk_MiB=shutil.disk_usage(tmp).free//pc.M,
                      engine=pc.ENGINES[engine] if pc.bundled(worker) else "External worker", bundled=bundled, reserve_percent=20)
        if model_path:
            model=portable.metadata(model_path)
            if context<512:
                raise ValueError("Choose at least 512 context tokens.")
            if low_memory and bundled and device=="cpu" and power in ("auto","eco"):
                model=pc.mapped_cpu_model(model)
            cap=min(context,model["shape"].get("context_max") or context)
            minimum=pc.admission(model,512)
            result["template_controls"]=model.get("controls",{})
            result.update(model=model["architecture"],parts=len(model["files"]),requested_context=context,
                          minimum_available_MiB=(minimum+pc.M-1)//pc.M, model_context_cap=cap,
                          target_available_MiB=(pc.admission(model,cap)+pc.M-1)//pc.M)
            try:
                cmd,_,plan=direct.prepare(Path(tmp),model,1,context,worker=worker)
            except MemoryError as exc:
                result.update(model_status="blocked",advice=str(exc))
                return result
            result.update(available_MiB=plan["available_bytes"]//pc.M,
                          model_status="reduced" if plan["reduced"] else "fits")
            if power!="learn" and (bundled or {"--poll","--poll-batch"}.issubset(options.replace(","," ").split())):
                direct.personal_profile(cmd,plan,power,None if bundled else options)
            launch=devices.for_launch(worker,None,target,device) if target=="metal" and device=="auto" else inventory
            devices.apply(cmd,plan,launch,device,result["worker"])
            direct.finalize_loading(cmd,plan,low_memory)
            plan["fallback"]=devices.lost_accelerator(target,plan["route"],device,launch)
            if power == "auto":
                direct.desktop_limits(cmd, plan, model)
                if bundled:
                    plan["kv"]="default"
                    direct.document_window(cmd,plan,model)
                if bundled and foreground:
                    direct.foreground(cmd,plan)
                if bundled:
                    import decode_policy
                    decode_policy.configure(cmd,plan,model,worker,state)
                    if chat:direct.interactive(cmd,plan,model,worker)
            if plan.get("backend")=="vulkan":result["engine"]="llama.cpp Vulkan"
            result["kernel_policy"]=backend.kernel_policy(result["worker"],plan["route"])
            result["chat_cache_MiB"]=plan["cache_mib"]
            result["gated_draft"]=plan.get("gated_draft",False)
            if "buffer_budget_bytes" in plan:
                result["optional_buffer_budget_MiB"]=plan["buffer_budget_bytes"]//pc.M
            for flag in ("explicit_fit", "demand_weights", "short_tail", "early_metal"):
                result[flag] = bool(plan.get(flag))
            result["mv_layout"]=plan.get("mv_layout","standard")
            result["qualified_decode"]=plan.get("qualified_decode")
            result["foreground"]=plan.get("foreground",False)
            result["execution"]=plan.get("execution","default")
            result["workload_policy"]=plan.get("workload_policy","default")
            result.update(loading=plan.get("loading","worker-default"),decode_threads=int(cmd[cmd.index("--threads")+1]),
                          prompt_threads=int(cmd[cmd.index("--threads-batch")+1]),
                          prompt_batch=int(cmd[cmd.index("--ubatch-size")+1]),route=plan["route"],model=model["architecture"],context=plan["context"],
                          reduced=plan["reduced"],profile=plan.get("profile","learn" if power=="learn" else "worker"),
                          estimated_MiB=plan["estimated_bytes"]//pc.M)
        return result

def digit_prompt(digit):
    # Isolate the payload from punctuation so small models can copy it literally.
    return f"Copy the following digit exactly. Output nothing else.\n\n{digit}"


def exercise(args, state):
    """Measure a live first and follow-up reply using disposable selection data."""
    import desktop
    import hashlib
    import time
    if args.model is None:
        raise ValueError("Provide a local GGUF path for --self-test.")
    state.mkdir(parents=True, exist_ok=True, mode=0o700)
    result=dict(system=platform.system(),cpu=platform.machine(),turns=[],
                version=VERSION,python=platform.python_version(),cpu_budget=direct.threads(),
                power={True:"battery",False:"AC",None:"unknown"}[power_source.read()])
    with tempfile.TemporaryDirectory(dir=state) as folder:
        start=time.perf_counter()
        with desktop.session(args,Path(folder)) as (endpoint,model,plan,mode,_):
            result["engine"]=plan["engine"]
            result["kernel_policy"]=backend.kernel_policy(backend.detect(pc.bundled(endpoint.worker)).target,plan["route"])
            for flag in ("explicit_fit", "demand_weights", "short_tail", "early_metal"):
                result[flag] = bool(plan.get(flag))
            result["mv_layout"]=plan.get("mv_layout","standard")
            result["qualified_decode"]=plan.get("qualified_decode")
            result["foreground"]=plan.get("foreground",False)
            result["execution"]=plan.get("execution","default")
            result["workload_policy"]=plan.get("workload_policy","default")
            result["chat_cache_MiB"]=plan["cache_mib"]
            result["gated_draft"]=plan.get("gated_draft",False)
            result["template_controls"]=plan.get("controls",{})
            result.update(advised_MiB=plan.get("advised_bytes",0)//pc.M, model_architecture=model.get("architecture"),
                          model_parts=len(model["files"]), selection=plan.get("selection","worker"),
                          loading=plan.get("loading","worker-default"),decode_threads=plan["decode_threads"],prompt_threads=plan["prompt_threads"],
                          prompt_batch=plan["prompt_batch"],route=plan["route"],fallback=plan["fallback"],worker=plan.get("backend","worker"),profile=plan.get("profile",mode),
                          requested_context=args.context, reduced=plan["reduced"],
                          available_MiB=plan["available_bytes"]//pc.M,estimated_MiB=plan["estimated_bytes"]//pc.M,
                          context=plan["context"],weights_MiB=model["size_bytes"]//pc.M,
                          startup_s=round(time.perf_counter()-start,4))
            history=[]
            for reference in ("5","7"):
                question=digit_prompt(reference)
                first=None
                def visible(text):
                    nonlocal first
                    if first is None and text.strip():
                        first=time.perf_counter()-start
                history=desktop.reply(endpoint,history,question,args.model_defaults,emit=visible,guard=True)
                end=time.perf_counter()
                result["turns"].append(dict(first_text_s=round(first,4),elapsed_s=round(end-start,4),
                                            exact=history[-1]["content"].strip()==reference))
                start=end
            # Hash the actual worker after timing. Never record paths, prompts or user identifiers.
            if getattr(endpoint,"worker",None):
                with Path(endpoint.worker).open("rb") as stream:
                    result["worker_sha256"]=hashlib.file_digest(stream,"sha256").hexdigest()
    result["schedule_events"]=plan.get("schedule_events",[])
    result["cpu_busy_gpu_bound"]=plan.get("cpu_busy_gpu_bound",0)
    return result


def validate_device(args,state):
    """Measure two isolated, real launches. Never send data off the computer."""
    if args.model is None:
        raise ValueError("Provide a local GGUF path for --validate-device.")
    if args.context < 512:
        raise ValueError("Choose at least 512 context tokens.")
    worker=pc.engine_worker(args.backend)
    target=backend.detect(pc.bundled(worker)).target
    inventory=(devices.for_launch(worker,None,target,args.device) if target=="cpu-x64"
               else devices.inspect(worker,portable.capabilities(worker)))
    report=dict(version=VERSION,system=platform.system(),cpu=platform.machine(),
                python=platform.python_version(),probe=inventory.status,
                accelerators=[dict(id=d.id,family=d.family,total_MiB=d.total_mib)
                              for d in inventory.devices],
                launches=[])
    for _ in range(2):
        run=exercise(args,state)
        report["launches"].append(run)
    a,b=report["launches"]
    report["stable_configuration"]=all(a[k]==b[k] for k in (
        "worker_sha256","route","context","model_architecture","prompt_batch","profile"))
    report["full_context"]=all(r["context"]==args.context for r in (a,b))
    report["fallback"]=any(r["fallback"] for r in (a,b))
    report["exact_replies"]=sum(t["exact"] for r in (a,b) for t in r["turns"])
    report["requested_route"]=args.device
    report["route_matched"]=not report["fallback"] and all(
        args.device=="auto" or r["route"].casefold()==args.device.casefold() for r in (a,b))
    report["status"]="passed" if (report["stable_configuration"] and report["full_context"]
        and report["route_matched"] and report["exact_replies"]==4) else "review"
    return report
