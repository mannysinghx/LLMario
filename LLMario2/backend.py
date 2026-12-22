"""P19 worker capabilities. Unknown engines keep their own kernels and placement."""
from dataclasses import dataclass
import os,platform

@dataclass(frozen=True)
class Backend:
    target: str
    native: bool
    metal: bool=False

    def configure(self,cmd,plan,profile):
        plan.update(backend=self.target,selection="guarded" if self.native else "worker")
        if not self.native:return
        if profile=="fixed":
            plan["selection"]="reference"
        if self.metal and profile=="adaptive":
            if not plan["reduced"] and plan["available_bytes"]-plan["estimated_bytes"]>2048*1024**2:
                plan["metal_chunk"]=128
        if self.metal and profile=="adaptive" and "--sleep-idle-seconds" not in cmd:
            cmd.extend(["--sleep-idle-seconds","300"])

def detect(bundled,system=None,machine=None):
    system=system or platform.system()
    machine=(machine or platform.machine()).lower()
    if bundled and system=="Windows" and machine in {"amd64","x86_64"}:
        return Backend("cpu-x64",True)
    if bundled and machine in {"arm64","aarch64"}:
        if system=="Darwin":return Backend("metal",True,True)
        if system=="Linux":return Backend("cpu-arm",True)
    return Backend("external",False)

def environment(env,plan):
    for key in ("LLMARIO_QWEN_GREEDY","LLMARIO_Q8_SHORT","LLMARIO_SINGLE_REWIND"):
        env.pop(key,None)
    if (plan.get("qwen4_metal") and plan.get("selection")=="guarded"
            and plan.get("backend")==plan.get("route")=="metal" and not plan.get("fallback")):
        env["LLMARIO_QWEN_GREEDY"]="1"
        env["LLMARIO_Q8_SHORT"]="1"
        if plan.get("adaptive_checkpoints") and plan.get("rollback_points")==1:
            env["LLMARIO_SINGLE_REWIND"]="1"
    if plan.get("backend")=="cpu-x64" and plan.get("selection")=="guarded" and plan.get("route")=="cpu":
        env["LLMARIO_QWEN_GREEDY"]="1"
    for key,active in (("LLMARIO_DYNAMIC_KV",plan.get("dynamic_cache")),
                       ("LLMARIO_ADAPTIVE_DECODE",plan.get("gated_draft"))):
        env.pop(key,None)
        if active:env[key]="1"
    env.pop("LLMARIO_BYTE_LANES",None)
    env.pop("LLMARIO_GROW_CHUNKS",None)
    env.pop("LLMARIO_Q6_BYTES",None)
    env.pop("LLMARIO_PAIR_LOAD",None)
    env.pop("LLMARIO_SHARED_LOGITS",None)
    env.pop("LLMARIO_JOIN_PREFILL",None)
    env.pop("LLMARIO_VECTOR_K",None)
    if (plan.get("backend") == plan.get("route") == "metal"
            and plan.get("selection") == "guarded" and plan.get("explicit_fit")
            and not plan.get("fallback") and not plan.get("reduced")):
        if plan.get("lanes_capable") and plan.get("qualified_decode")=="byte-lanes":
            env["LLMARIO_BYTE_LANES"]="1"
        if plan.get("growing_capable") and plan.get("qualified_decode")=="grow-chunks":
            env["LLMARIO_GROW_CHUNKS"]="1"
        if plan.get("q6_capable") and plan.get("qualified_decode")=="q6-bytes":
            env["LLMARIO_Q6_BYTES"]="1"
        if plan.get("pair_load_capable") and plan.get("qualified_decode")=="pair-load":
            env["LLMARIO_PAIR_LOAD"]="1"
        if plan.get("shared_logits_capable") and plan.get("qualified_decode") == "shared-logits":
            env["LLMARIO_SHARED_LOGITS"]="1"
        if plan.get("joined_prefill") and plan.get("adaptive_checkpoints") and plan.get("short_tail"):
            env["LLMARIO_JOIN_PREFILL"]="1"
        if plan.get("vector_capable") and plan.get("qualified_decode") == "vector-k":
            env["LLMARIO_VECTOR_K"]="1"
    env.pop("LLMARIO_K_ROWS",None)
    if (plan.get("backend") == plan.get("route") == "metal"
            and plan.get("row_capable") and plan.get("qualified_decode") == "row1-k"):
        env["LLMARIO_K_ROWS"]="1"
    env.pop("LLMARIO_PACKED_K",None)
    if (plan.get("backend")=="metal" and plan.get("route")=="metal"
            and plan.get("qualified_decode")=="packed-k" and plan.get("packed_capable")):
        env["LLMARIO_PACKED_K"]="1"
    env.pop("LLMARIO_FIXED_K",None)
    if (plan.get("backend")=="metal" and plan.get("route")=="metal"
            and plan.get("qualified_decode")=="fixed-k"):
        env["LLMARIO_FIXED_K"]="1"
    env.pop("LLMARIO_MV_LAYOUT",None)
    if plan.get("mv_layout") in ("sg1","sg4") and plan.get("backend")=="metal":
        env["LLMARIO_MV_LAYOUT"]=plan["mv_layout"]
    if plan.get("early_metal"):
        env["LLMARIO_EARLY_METAL"]="1"
    if plan.get("short_tail"):
        env["LLMARIO_SHORT_TAIL"]="1"
    if plan.get("demand_weights"):
        env["LLMARIO_METAL_DEMAND"]="1"
    if plan.get("adaptive_checkpoints"):
        env["LLMARIO_ADAPT_CHECKPOINTS"]="1"
    if plan.get("inline_budget"):
        env["LLMARIO_INLINE_BUDGET"]="1"
    elif plan.get("selection")=="guarded":env["LLMARIO_HANDOFF"]="1"
    if plan.get("selection")=="reference":env["LLMARIO_REFERENCE"]="1"
    if plan.get("backend")=="metal" and plan.get("metal_chunk")==128:
        env["LLMARIO_METAL_CHUNK"]="128"
    return env


def kernel_policy(target, route):
    """Describe dispatch ownership, not execution of every layer."""
    if target=="metal" and (route=="metal" or route.lower().startswith("mtl")):
        return "metal-family-and-shape"
    if target=="cpu-x64" and route=="cpu":
        return "x64-avx2"
    if target=="cpu-arm" and route=="cpu":
        return "arm-dot-product"
    if target=="metal" and route=="cpu":
        return "bundled-cpu"
    return "worker-managed"
