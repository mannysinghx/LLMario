"""Learn one microbatch setting locally, from completed document sessions."""
import statistics
import json
import tempfile
import os
import platform
import subprocess
from pathlib import Path

import calibration

def hardware():
    """Transient inputs to the local profile hash. No machine identifiers."""
    host = platform.system()
    facts = [os.cpu_count(), os.environ.get("PROCESSOR_IDENTIFIER")]
    try:
        if host == "Darwin":
            import fast_header
            facts.append(fast_header.hardware_string() or subprocess.check_output(
                ["sysctl","-n","machdep.cpu.brand_string","hw.memsize","hw.physicalcpu"],
                timeout=1, stderr=subprocess.DEVNULL).decode().strip())
        elif host == "Linux":
            with Path("/proc/cpuinfo").open() as f:
                facts.extend(line.strip() for line in f.read(8192).splitlines()
                             if line.split(":")[0].strip() in {"model name","CPU part","Features","flags"})
            facts.append(sorted(os.sched_getaffinity(0)))
            for name in ("cpu.max", "memory.max"):
                file = Path("/sys/fs/cgroup")/name
                if file.exists():
                    facts.append(file.read_text().strip())
    except (AttributeError,OSError,ValueError,subprocess.SubprocessError):
        pass
    return facts


class Prefill(calibration.Session):
    def observe(self,prompt,cached,tokens,visible,elapsed,stop):
        if type(prompt)!=int or type(cached)!=int or not 0<=cached<=prompt:return
        if type(tokens)!=int or tokens<=0 or not visible or elapsed<visible:return
        # Separate document ingestion from editing a document already in KV.
        # A long reused prefix has different attention cost for the same new text.
        before = prompt-cached
        if getattr(self,"switched",False) and cached>prompt//4:
            # This wait also includes saving one chat and restoring another.
            return
        if (getattr(self,"track_prefix",False) and stop=="stop" and cached>=4096
                and cached>prompt*3//4 and 8<=before<128 and 0<visible<600):
            # Reused prompts have fixed costs. Compare wall seconds at like
            # prefix and suffix sizes, separately from fresh prefill rates.
            key=f"c{cached.bit_length()}-{before.bit_length()}"
            self.samples.setdefault(key,[]).append(visible)
            if tokens>=4 and elapsed>visible and not getattr(self,"drafted",False):
                rate=(elapsed-visible)/(tokens-1)
                if 0<rate<600:self.samples.setdefault("r"+key[1:],[]).append(rate)
        if cached>prompt//4:
            if before<512:return
            if not self.path or len(self.history)>=4 or stop!="stop":return
            key=f"p{before.bit_length()}-reuse{cached.bit_length()}"
            rate=visible/before
            if 0<rate<600:self.samples.setdefault(key,[]).append(rate)
            return
        if getattr(self,"drafted",False):
            # Accepted drafts make generation speed depend on the text, not on
            # the prompt batch. Record only the prefill rate.
            tokens=1
        super().observe(prompt,cached,tokens,visible,elapsed,stop)

    def save(self):
        if getattr(self,"watching",False):
            self.save_health()
            return
        # Ignore chat-only sessions and never let them consume a comparison.
        document = {k for k in self.samples if k.startswith("p")}
        if not document:
            return
        # A changed workload cannot justify a batch decision. Restart at
        # the original width, never label a half-width trial as the baseline.
        if self.history and not document.intersection(*(set(r) for r in self.history)):
            if selection(self.history) == 0:
                self.history = []
            else:
                try:
                    self.path.unlink(missing_ok=True)
                except OSError:
                    pass
                return
        super().save()

    def health(self):
        # Expire the veto with this exact calibration. Keep no message data.
        try:
            record=json.loads(self.path.with_suffix(".health").read_text())
            if record["stamp"]==self.path.stat().st_mtime_ns and record["strikes"] in (1,2):
                return record["strikes"]
        except (OSError,ValueError,KeyError,TypeError):
            pass
        return 0

    def save_health(self):
        # Compare with both original-width runs. Require two bad sessions
        # before reverting. A healthy comparable session clears one strike.
        a,_,_,b=self.reference
        keys=self.samples.keys() & a.keys() & b.keys()
        if not keys:return
        slow=any(statistics.median(self.samples[k])>1.20*max(a[k],b[k]) for k in keys)
        target=self.path.with_suffix(".health")
        try:
            if self.path.stat().st_mtime_ns!=self.stamp:return
            if not slow:
                target.unlink(missing_ok=True)
                return
            with tempfile.NamedTemporaryFile("w",dir=self.path.parent,delete=False) as fp:
                json.dump(dict(stamp=self.stamp,strikes=min(2,self.health()+1)),fp)
            os.replace(fp.name,target)
        except OSError:
            pass


def rejected(history):
    """Avoid a second poor trial when comparable document work got much slower."""
    if len(history) != 2:return False
    a,b=history
    common=a.keys() & b.keys()
    return any(k.startswith(("p","c","r")) and b[k]>1.20*a[k] for k in common)


def selection(history):
    if rejected(history):return 0
    if len(history)<4:return (0,1,1,0)[len(history)]
    common=set.intersection(*(set(r) for r in history))
    prefill=[k for k in common if k.startswith("p")]
    if not prefill:return 0
    # Require repeatable rates for each setting before applying a speedup.
    for a,b in ((0,3),(1,2)):
        for key in common:
            slow,fast = sorted((history[a][key],history[b][key]),reverse=True)
            if slow > fast*1.15:
                return 0
    for a,b in ((0,1),(3,2)):
        if any(history[b][k]>1.05*history[a][k] for k in common):return 0
        if statistics.median(history[b][k]/history[a][k] for k in prefill)>.95:return 0
    return 1

def large_choice(history):
    """Use a wider prefill only when comparable decode work also stays fast."""
    if len(history)>=2:
        base,trial=history[:2]
        if "open" in base and "open" in trial and trial["open"]>1.20*base["open"]:
            return 0,True
        if any(k.startswith("d") and trial[k]>1.05*base[k] for k in base.keys() & trial.keys()):
            return 0,True
    if len(history)==4:
        common=set.intersection(*(set(h) for h in history))
        if not any(k.startswith("d") for k in common):
            return 0,True
    return selection(history), len(history)==4 or rejected(history)


def configure(cmd,plan,state,model,options):
    if plan.get("loading") in ("mapped-compact","cpu-unpacked"):return None
    if plan.get("profile")!="adaptive" or plan["reduced"] or plan.get("fallback"):return None
    if plan.get("kv")=="q8_0":return None
    if options is not None and "--ubatch-size" not in options.split():return None
    if plan["context"]<1024 or plan["available_bytes"]-plan["estimated_bytes"]<2<<30:return None
    idx=cmd.index("--ubatch-size")+1
    current=int(cmd[idx])
    if current<256:return None
    large=(plan.get("workload_policy")=="large-local" and options is None
           and current==512 and "--batch-size" in cmd and int(cmd[cmd.index("--batch-size")+1])>=1024)
    if large and plan.get("execution")=="metal-mapped":
        # Hold the original batch under memory pressure. Neither a larger
        # graph nor another timing trial is appropriate on this launch.
        plan.update(microbatch=current,tuning="bounded")
        return None
    pair=(512,1024) if large else (current,current//2)
    placement=["prefill-v5",hardware(),plan["backend"],plan["cache_profile"],plan.get("kv"),pair]
    if "--threads-batch" in cmd:placement.append(cmd[cmd.index("--threads-batch")+1])
    meter=Prefill(state,cmd[0],model,plan["context"],int(cmd[cmd.index("--threads")+1]),"prefill",placement)
    if not meter.path:return None
    chosen,finished=large_choice(meter.history) if large else (
        selection(meter.history),len(meter.history)==4 or rejected(meter.history))
    meter.track_prefix=True
    status="selected" if finished else "sampling"
    if finished and chosen:
        try:
            meter.stamp=meter.path.stat().st_mtime_ns
            if meter.health()>=2:
                chosen=0
                status="reverted"
            else:
                meter.watching=True
                meter.reference,meter.history=meter.history,[]
        except OSError:
            chosen=0
    batch=pair[chosen]
    cmd[idx]=str(batch)
    plan.update(microbatch=batch,tuning=status)
    return meter if not finished or chosen else None

def status(plan):
    if plan.get("tuning"):
        label="Testing" if plan["tuning"]=="sampling" else "Selected"
        if plan["tuning"]=="bounded":label="Memory-limited"
        if plan["tuning"]=="reverted":label="Restored"
        return f" · {label} batch {plan['microbatch']}"
    if plan.get("reduced"):
        return f" · Reduced from {plan['requested']:,}"
    return ""
