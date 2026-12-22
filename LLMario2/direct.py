"""Private single-user worker. No model-family or benchmark-specific dispatch."""
from pathlib import Path
import os,platform,subprocess,secrets
from functools import lru_cache
import personal as pc
import calibration,backend

def cpu_capacity(affinity,group=Path("/sys/fs/cgroup")):
    # Affinity can span the entire host even with a small cgroup CPU quota.
    # Use whole threads, leaving fractional capacity to the UI and OS.
    try:
        quota,period=(group/"cpu.max").read_text().split()
        if quota=="max":return affinity
        quota,period=int(quota),int(period)
    except (OSError,ValueError):
        try:
            quota=int((group/"cpu/cpu.cfs_quota_us").read_text())
            period=int((group/"cpu/cpu.cfs_period_us").read_text())
        except (OSError,ValueError):return affinity
    if quota<=0 or period<=0:return affinity
    return max(1,min(affinity,quota//period))

@lru_cache(maxsize=1)
def performance_cores():
    import fast_header
    probe=fast_header.mac_probe("cores")
    n=probe() if probe else 0
    if n>0:return n
    return int(subprocess.check_output(["sysctl","-n","hw.perflevel0.physicalcpu"],timeout=1))

def threads():
    n=len(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else (os.cpu_count() or 1)
    if pc.LINUX:n=cpu_capacity(n)
    if platform.system()=="Darwin":
        try:n=performance_cores()
        except (OSError,ValueError,subprocess.SubprocessError):pass
    return max(1,min(n,12))

def prepare(home,model,port,requested=8192,limit=None,mode="auto",worker=None):
    if mode not in ("auto","conservative","draft"):raise ValueError(mode)
    worker=worker or pc.WORKER
    if not pc.bundled(worker) and model.get("on_demand_bytes"):
        model=dict(model,on_demand_bytes=0)
    free=pc.available()
    plan=pc.plan(model,min(free,limit) if limit is not None else free,requested)
    plan["weight_bytes"]=model["size_bytes"]
    key=secrets.token_hex(32)
    secret=home/"access"
    with os.fdopen(os.open(secret,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600),"w") as f:f.write(key+"\n")
    apple=pc.bundled(worker) and platform.system()=="Darwin" and platform.machine()=="arm64"
    cpu=(pc.LINUX or os.name=="nt") and pc.bundled(worker)
    headroom=plan["available_bytes"]-plan["estimated_bytes"]
    wide=apple and headroom>2048*pc.M and not plan["reduced"] and mode!="conservative"
    count=str(threads())
    cmd=[str(worker),"--host","127.0.0.1","--port",str(port),"--api-key-file",str(secret),
        "--model",model["path"],"--alias","local","--no-webui","--jinja","--parallel","1",
        "--ctx-size",str(plan["context"]),"--batch-size","2048","--ubatch-size",str(1024 if wide else 512),
        "--threads",count,"--threads-batch",count,"--cache-ram",str(plan["cache_mib"]),
        "--ctx-checkpoints","2","--flash-attn","auto","--cache-reuse","256"]
    if apple or cpu:cmd+=["--n-gpu-layers","999" if apple else "0"]
    if mode!="conservative":
        cmd+=["--no-warmup"]
        if pc.bundled(worker):
            # The active slot keeps the prompt. Independent jobs, checks and
            # retries never return to an earlier prompt, so keep no copies.
            # interactive() restores a bounded cache for ordinary chat.
            cmd[cmd.index("--cache-ram")+1]="0"
            plan["cache_mib"]=0
            cmd[cmd.index("--ctx-checkpoints")+1]="1"
            cmd+=["--threads-http","2"]
            if cpu:
                cmd[cmd.index("--ubatch-size")+1]="256"
                cmd+=["--poll","0"]
            if wide and model["size_bytes"]>4*1024*pc.M:
                cmd[cmd.index("--ubatch-size")+1]="512"

    if mode=="draft":cmd+=["--spec-type","ngram-simple"]
    return cmd,key,plan

def select(requested,model_defaults,external,options,model,context):
    if model_defaults or (external and "ngram-simple" not in options):
        return "conservative" if requested=="conservative" else "auto"
    if requested is not None:return requested
    # Conversational generation has few reliable matches. "draft" stays an
    # explicit, ungated option for repetitive editing. interactive() adds the
    # acceptance-gated form to ordinary Auto chat.
    return "auto"

def apply_profile(cmd,plan,profile,external_options=None):
    """Adjust only a compatible bundled worker within the current memory plan."""
    if profile not in ("base","lean","eco"):raise ValueError(profile)
    plan["profile"]=profile
    if profile=="base":return
    def setflag(key,value):
        if key in cmd:cmd[cmd.index(key)+1]=str(value)
        else:cmd.extend([key,str(value)])
    setflag("--poll",0)
    setflag("--poll-batch",0)
    n=int(cmd[cmd.index("--threads")+1])
    if external_options is not None:
        # Leave placement, batch sizes and thread counts to unknown devices.
        if profile=="eco" and "--sleep-idle-seconds" in external_options:
            setflag("--sleep-idle-seconds",300)
        return
    cpu=pc.LINUX or os.name=="nt"
    if profile=="eco":
        setflag("--sleep-idle-seconds",300)
        n=max(1,n//2) if cpu else min(n,2)
        setflag("--ubatch-size",256 if cpu else 512)
    elif not cpu:
        n=min(n,4)
        if not plan["reduced"] and plan["available_bytes"]-plan["estimated_bytes"]>2048*pc.M:
            setflag("--ubatch-size",1024)
    elif not plan["reduced"]:
        setflag("--ubatch-size",512)
    setflag("--threads",n)
    setflag("--threads-batch",n)

def needs_compact(plan):
    """Reserve at least 2 GiB or one model's size in remaining unified memory."""
    spare = plan["available_bytes"] - plan["estimated_bytes"]
    reserve = max(2 << 30, plan.get("weight_bytes", 0))
    return plan["reduced"] or spare <= reserve

def personal_profile(cmd,plan,power,options=None):
    device=backend.detect(options is None)
    if power=="fixed":
        plan["profile"]="fixed"
    elif power=="eco" or calibration.battery():
        apply_profile(cmd,plan,"eco",options)
    elif device.metal and needs_compact(plan):
        # Start with the low-power profile, then cap mapped staging below.
        apply_profile(cmd,plan,"eco")
        plan["profile"]="compact"
    else:
        # Restore the four-thread lean profile for GPU-backed interactive work.
        apply_profile(cmd,plan,"lean",options)
        if device.target in ("cpu-arm","cpu-x64"):
            n=int(cmd[cmd.index("--threads-batch")+1])
            # Keep full prompt parallelism. Leave one core for the desktop
            # during bandwidth-bound decoding on small multicore CPUs.
            roomy=not plan["reduced"] and plan["available_bytes"]-plan["estimated_bytes"]>=2<<30
            cmd[cmd.index("--ubatch-size")+1]="512" if roomy and 4<=n<=8 else "256"
            if 4<=n<=8:cmd[cmd.index("--threads")+1]=str(n-1)
        plan["profile"]="adaptive"
    device.configure(cmd,plan,plan["profile"])
    # Lean tuning can widen the graph after prepare() sized it for large weights.
    if device.metal and plan["profile"]=="adaptive" and plan.get("weight_bytes",0)>4<<30:
        pos=cmd.index("--ubatch-size")+1
        cmd[pos]=str(min(512,int(cmd[pos])))
        plan["loading"]="bounded-metal"
    # Bound staging memory on bundled workers under tight headroom. Keep
    # normal worker defaults on conservative retries and external devices.
    if device.native and power!="fixed" and "--model" in cmd and needs_compact(plan):
        cmd.extend(["--load-mode","mmap"])
        for key,limit in (("--batch-size",512),("--ubatch-size",256)):
            pos=cmd.index(key)+1
            cmd[pos]=str(min(limit,int(cmd[pos])))
        plan["loading"]="mapped-compact"

def finalize_loading(cmd,plan,low_memory=False):
    """Keep CPU repacking by default because it can change numerical results."""
    compact=plan.get("loading")=="mapped-compact"
    if low_memory:
        if plan.get("selection")!="guarded" or plan["route"]!="cpu":
            raise ValueError("--low-memory requires the bundled CPU route with Auto or Eco. Try --device cpu.")
        if not compact:
            cmd.extend(["--load-mode","mmap"])
        cmd.append("--no-repack")
        plan["loading"]="cpu-unpacked"
        plan["cache_profile"]=[*plan["cache_profile"],"cpu-unpacked"]
    elif compact and plan["route"]!="cpu":
        cmd.append("--no-repack")

def advise_startup(model,plan):
    """Ask Darwin to stage a bounded prefix while spawning a large Metal worker."""
    if (plan.get("loading")!="bounded-metal" or plan.get("route")!="metal"
            or plan.get("fallback") or needs_compact(plan) or platform.system()!="Darwin"):
        return 0
    import fcntl,struct
    try:
        with open(model["path"],"rb") as source:
            count=min(os.fstat(source.fileno()).st_size,128<<20)
            if count<=0:return 0
            # Darwin F_RDADVISE and struct radvisory (off_t, int, padding).
            fcntl.fcntl(source,44,struct.pack("@qi4x",0,count))
            return count
    except OSError:
        return 0


def select_execution(cmd,plan):
    """Select native execution only after placement and memory admission."""
    if (plan.get("selection")!="guarded" or plan.get("profile")!="adaptive"
            or plan.get("fallback") or plan.get("reduced")
            or plan.get("loading") in ("mapped-compact","cpu-unpacked")):
        return
    if plan.get("route")=="cpu" and plan.get("backend") in ("cpu-arm","cpu-x64"):
        # Recheck the process budget after placement. Preserve a separate
        # prompt pool and leave one core free on larger personal hosts.
        budget=threads()
        for flag,cap in (("--threads",budget-1 if budget>=4 else budget),
                         ("--threads-batch",budget)):
            idx=cmd.index(flag)+1
            cmd[idx]=str(min(int(cmd[idx]),cap))
        plan["execution"]="cpu-split"
    elif (plan.get("route")=="metal" and plan.get("backend")=="metal"
            and plan.get("weight_bytes",0)>4<<30 and "--model" in cmd
            and "--load-mode" not in cmd and not needs_compact(plan)):
        # Large weights share unified memory with the desktop. Keep the
        # mapped path stable across pressure transitions and model reopens.
        # This also suppresses the 1024-token trial in tuning.configure.
        if plan.get("loading") in ("pressure-no-prefetch", "bounded-metal"):
            cmd.extend(["--load-mode","mmap","--no-repack"])
            plan["execution"]="metal-mapped"
            plan["loading"]="mapped-metal"
        else:
            plan["execution"]="metal-staged"
        plan["cache_profile"].append(plan["execution"])


def desktop_limits(cmd, plan, model, recovery=False):
    """Apply after placement and before any learned settings are selected."""
    def cap(flag, upper):
        index = cmd.index(flag) + 1
        cmd[index] = str(min(int(cmd[index]), upper))

    if recovery and plan["route"] == "cpu":
        # A recovery server can otherwise inherit the full accelerator host
        # thread budget. Bound contention even when device discovery failed.
        cap("--threads", 4)
        cap("--threads-batch", 4)
        cap("--ubatch-size", 256)
        cap("--batch-size", 512)
        plan["recovery_limits"] = True
        return
    if plan.get("selection") != "guarded":
        return
    plan["inline_budget"] = True
    # Size optional buffers from the spendable part of memory only.
    # The OS and desktop reserve is never available for checkpoint copies.
    budget = max(0, plan["available_bytes"] * 4 // 5 - plan["estimated_bytes"])
    plan["buffer_budget_bytes"] = budget
    # Automatic fitting scans the vocabulary again. Skip it only when the
    # bundled worker already has a complete placement and ample headroom.
    layers = {("metal", "metal"): "999", ("cpu-arm", "cpu"): "0", ("cpu-x64", "cpu"): "0"}.get(
        (plan.get("backend"), plan.get("route")))
    def pinned(flag, value):
        return cmd.count(flag) == 1 and cmd[cmd.index(flag)+1:cmd.index(flag)+2] == [value]
    # Compact can still have a fully pinned placement and enough room for
    # two snapshots. Preserve the reduced batch and all admission checks.
    compact = (layers == "999" and plan.get("profile") == "compact"
               and plan.get("loading") == "mapped-compact" and budget >= 1 << 30
               and plan["available_bytes"] - plan["estimated_bytes"] > 2 << 30)
    if (layers and (plan.get("profile") == "adaptive" or compact) and not recovery
            and not plan.get("reduced") and not plan.get("fallback")
            and budget >= 512 * pc.M and "--fit" not in cmd
            and pinned("--ctx-size", str(plan.get("context")))
            and pinned("--n-gpu-layers", layers)):
        cmd.extend(["--fit", "off"])
        plan["explicit_fit"] = True
        if layers == "999":
            plan["demand_weights"] = True
            if compact:
                plan["compact_fit"] = True
            if (plan.get("weight_bytes",0)>4<<30 and "--spec-type" not in cmd
                    and plan.get("profile")=="adaptive"):
                plan["mv_layout"]="sg1"
            # A paired 9B retest favored standard submission. Restrict the
            # early path to the small-weight range covered by the pilot.
            if (plan.get("metal_chunk") == 128 and "--spec-type" not in cmd
                    and 0 < plan.get("weight_bytes", 0) <= 1 << 30):
                plan["early_metal"] = True
    if plan.get("loading") == "mapped-compact" and budget < 512 * pc.M:
        cap("--ubatch-size", 128)
        cap("--batch-size", 256)
        plan["workload_policy"] = "tight-memory"
    if plan.get("loading") == "bounded-metal" and not pressure_allows_staging():
        plan["loading"] = "pressure-no-prefetch"
    if (model.get("architecture")=="qwen4exp" and layers=="999" and not recovery
            and not plan.get("fallback") and plan.get("profile") in ("compact","adaptive")
            and pinned("--parallel","1") and pinned("--ctx-checkpoints","1")
            and "--spec-type" not in cmd and "--no-warmup" in cmd):
        # The single checkpoint at the end supersedes earlier copies. Keep
        # reduced-context launches on their original allocation and batch.
        plan.update(qwen4_metal=True,adaptive_checkpoints=True,rollback_points=1)
        if (plan.get("loading")=="mapped-compact" and not plan.get("reduced")
                and budget>=512*pc.M and plan["context"]>=1024
                and pinned("--ubatch-size","256") and pinned("--batch-size","512")):
            cmd[cmd.index("--ubatch-size")+1]="512"
            cmd[cmd.index("--batch-size")+1]="1024"
            plan["qwen4_wide"]=True
        plan["cache_profile"].append("qwen4-v1")
    select_execution(cmd,plan)
    # Leave the prompt thread pool intact. Only change native single-slot
    # Metal decoding on small, non-recurrent, non-expert attention models.
    if (plan.get("profile")=="adaptive" and plan.get("backend")=="metal"
            and plan.get("route")=="metal" and not recovery and not plan.get("fallback")
            and not plan.get("reduced") and not plan.get("loading")
            and 0<plan.get("weight_bytes",0)<=1<<30 and model.get("dense_attention")
            and not model.get("shape",{}).get("state_bytes_per_seq")
            and "--threads" in cmd):
        cap("--threads",2)
        plan["execution"]="metal-small-dense"
        plan["cache_profile"].append("metal-small-dense")
    if plan.get("profile") != "adaptive" or plan["context"] < 8192:
        return
    # Retain a second rollback point only with ample space for state.
    state = model.get("shape", {}).get("state_bytes_per_seq") or 0
    spare = plan["available_bytes"] - plan["estimated_bytes"]
    if 0 < state <= 64 * pc.M and budget >= 2 * state and spare > max(2 << 30, 4 * state) and not plan["reduced"]:
        cmd[cmd.index("--ctx-checkpoints") + 1] = "2"
        plan["rollback_points"] = 2
    # Keep the initial width chosen by the hardware planner on roomy
    # machines. Shorter recurrent windows benefit from a closer edit point.
    if spare < 4 << 30 or plan["reduced"] or (state and plan["context"] < 16384):
        cap("--ubatch-size", 512)
    if (plan.get("weight_bytes",0) > 4 << 30 and plan.get("backend")=="metal"
            and plan.get("route")=="metal" and not plan["reduced"]
            and budget >= 2 << 30 and not needs_compact(plan)):
        plan["workload_policy"] = "large-local"
    if plan.get("rollback_points") == 2:
        plan["adaptive_checkpoints"] = True
    plan["cache_profile"].extend(["adaptive-prefix-v1", plan.get("rollback_points", 1)])


def pressure_allows_staging():
    """Darwin reports 1 for normal. Skip speculative reads on unknown status."""
    import ctypes
    try:
        level = ctypes.c_int()
        length = ctypes.c_size_t(ctypes.sizeof(level))
        result = ctypes.CDLL(None).sysctlbyname(b"kern.memorystatus_vm_pressure_level",
            ctypes.byref(level), ctypes.byref(length), None, 0)
        return result == 0 and level.value == 1
    except (OSError, AttributeError):
        return False


def foreground(cmd, plan):
    """Optional single-user trial. Never widen an admitted memory allocation."""
    if (plan.get("selection") != "guarded" or plan.get("fallback") or plan.get("reduced")
            or plan.get("buffer_budget_bytes", 0) < 512 * pc.M):
        return
    idx = cmd.index("--threads") + 1
    prompt = int(cmd[cmd.index("--threads-batch") + 1])
    if (plan.get("route") == "cpu" and plan.get("execution") == "cpu-split"
            and plan.get("profile") == "adaptive" and prompt == 4 and threads() == 4):
        # Only on explicit request, let decode use the fourth eligible core.
        cmd[idx] = "4"
    else:
        return
    plan["foreground"] = True
    plan["cache_profile"].extend(["foreground-v1", int(cmd[idx])])


def document_window(cmd, plan, model):
    """Use two bounded snapshots only on admitted, single-slot recurrent workers."""
    state = model.get("shape", {}).get("state_bytes_per_seq") or 0
    compact = plan.get("compact_fit") and plan.get("profile")=="compact"
    if (not plan.get("explicit_fit") or plan.get("selection") != "guarded"
            or (not compact and plan.get("profile") != "adaptive") or plan.get("reduced") or plan.get("fallback")
            or (not compact and plan.get("loading") in ("mapped-compact", "cpu-unpacked"))
            or plan.get("kv") != "default" or not 0 < state <= 64 * pc.M
            or plan["context"] < 1024 or plan.get("buffer_budget_bytes", 0) < 2 * state
            or plan["available_bytes"] - plan["estimated_bytes"] <= 2 << 30
            or "--spec-type" in cmd or "--checkpoint-min-step" in cmd
            or "--parallel" not in cmd or cmd[cmd.index("--parallel")+1] != "1"):
        return False
    cmd[cmd.index("--ctx-checkpoints")+1] = "2"
    cmd.extend(["--checkpoint-min-step", "48"])
    plan.update(short_tail=True, rollback_points=2, adaptive_checkpoints=True)
    plan["cache_profile"].append("short-tail-v1")
    return True


def interactive(cmd, plan, model, worker):
    """Settings for one person moving between chats on a single slot.

    Call after placement and every other planner. Several of them stand down
    when --spec-type is present, and n-gram drafting is compatible with all
    of them because it adds no second model context.
    """
    if (plan.get("selection") != "guarded" or plan.get("fallback") or plan.get("reduced")
            or cmd[cmd.index("--parallel")+1] != "1"):
        return
    native = worker == pc.WORKER
    metal = plan.get("backend") == plan.get("route") == "metal"
    roomy = plan.get("profile") == "adaptive" or bool(plan.get("compact_fit"))
    # Sleeping discards the open chat as well as the weights, so the next message
    # pays for a reload and a full reread. Placement found room for these launches
    # and macOS can reclaim mapped weights while they are idle. Repacked CPU
    # weights cannot be reclaimed, so other routes keep five minutes.
    if metal and roomy and "--sleep-idle-seconds" in cmd:
        cmd[cmd.index("--sleep-idle-seconds")+1] = "3600"
    sleeps_soon = "--sleep-idle-seconds" in cmd and cmd[cmd.index("--sleep-idle-seconds")+1] == "300"
    # Returning to an earlier chat otherwise rereads all of it. Use at most half
    # of the optional buffer budget, which already excludes the 20% reserve.
    # Only the native worker shrinks its cache when the system runs short of
    # memory, and Windows reports no pressure level to it. It also trims to
    # 1 GiB a minute after a switch, so 2 GiB is only a short-lived peak.
    adaptive = native and os.name != "nt"
    ceiling = 2048 if adaptive else 1024
    limit = min(ceiling, plan.get("buffer_budget_bytes", 0) // 2 // pc.M)
    # The worker saves the chat being left before it restores the other one, so
    # a cache too small for both evicts the one it needs. Require room for two
    # chats of 4096 tokens, or half the context each when that is shorter.
    needed = max(256, (pc.estimate(model, min(plan["context"], 8192)) - pc.estimate(model, 0)) // pc.M)
    # A sleeping worker keeps these copies but drops them on waking. Low-memory
    # CPU launches need the space for paging expert weights.
    if roomy and not sleeps_soon and limit >= needed and plan.get("loading") != "cpu-unpacked":
        cmd[cmd.index("--cache-ram")+1] = str(limit)
        plan["cache_mib"] = limit
        plan["dynamic_cache"] = adaptive
    # The gate exists only in the native worker, and only Metal was measured.
    # Qwen4 uses its own greedy and rewind paths, which are untested with drafts.
    if (native and metal and plan.get("profile") in ("adaptive", "compact")
            and not plan.get("qwen4_metal") and "--spec-type" not in cmd):
        cmd.extend(["--spec-type", "ngram-simple"])
        plan["gated_draft"] = True


def independent_prompts(cmd, plan, model):
    if plan.get("short_tail"):
        plan.update(workload_policy="independent", microbatch=int(cmd[cmd.index("--ubatch-size")+1]))
        return True
    """Keep a rewind point before a changed question on recurrent workers."""
    state = model.get("shape", {}).get("state_bytes_per_seq") or 0
    if (plan.get("selection") != "guarded" or plan.get("profile") != "adaptive"
            or plan.get("fallback") or plan.get("reduced") or plan.get("kv") != "default"
            or not 0 < state <= 64 * pc.M or plan["context"] < 1024
            or plan.get("buffer_budget_bytes",0) < 2 * state
            or plan["available_bytes"] - plan["estimated_bytes"] <= 2 << 30):
        return False
    # The worker takes snapshots 4 and 4+ubatch tokens before prompt end.
    # Its normal long-document filter omits the second for shorter inputs.
    pos = cmd.index("--ubatch-size") + 1
    cmd[pos] = str(min(128, int(cmd[pos])))
    cmd[cmd.index("--ctx-checkpoints")+1] = "2"
    plan.update(rollback_points=2, adaptive_checkpoints=False,
                workload_policy="independent", microbatch=int(cmd[pos]))
    return True


def pair_estimate(model,context):
    """Share only weights. Reserve separate KV, recurrent state and scratch space."""
    return 2*pc.estimate(model,context)-model["size_bytes"]+model.get("on_demand_bytes",0)


def paired_prompts(cmd,plan,model,inventory):
    """Admit two independent jobs without halving either context."""
    if (plan.get("profile")!="adaptive" or plan.get("reduced") or plan.get("fallback")
            or plan.get("kv")!="default" or plan.get("route") in (None,"worker")
            or plan.get("loading") in ("mapped-compact","cpu-unpacked")
            or "--spec-type" in cmd or plan["context"]%256
            or cmd[cmd.index("--parallel")+1]!="1"
            or cmd[cmd.index("--ctx-size")+1]!=str(plan["context"])):
        return False
    needed=pair_estimate(model,plan["context"])
    budget=plan["available_bytes"]*4//5-needed
    if budget<0:return False
    if plan.get("backend")=="external" and plan["route"]!="cpu":
        device=next((d for d in inventory.devices if d.id==plan["route"]),None)
        if not device or device.free_mib*pc.M*4//5<needed:return False
    cmd[cmd.index("--parallel")+1]="2"
    cmd[cmd.index("--ctx-size")+1]=str(2*plan["context"])
    # Neither prompt has a follow-up. Do not retain per-slot rewind copies.
    cmd[cmd.index("--ctx-checkpoints")+1]="0"
    cmd[cmd.index("--cache-ram")+1]="0"
    plan.update(estimated_bytes=needed,buffer_budget_bytes=budget,cache_mib=0,
                workload_policy="paired",slots=2,rollback_points=0,adaptive_checkpoints=False)
    return True
