"""Summarize prefill timing with VORTEX_HOST_TIMING=1 and normal Metal passes."""
import json
import re
import sys
from pathlib import Path

if len(sys.argv) < 2:
    raise SystemExit("usage: summarize-host.py RUN_DIR/out-TAG.txt ...")
traces = {}
for filename in sys.argv[1:]:
    path = Path(filename)
    tag = path.stem.removeprefix("out-")
    guard = path.with_name(f"guard-{tag}.log").read_text()
    if "STOPPED" in guard or "rc 0 " not in guard:
        raise SystemExit(f"incomplete run {tag}")
    text, sep, tail = path.read_text().partition("prompt of 2000 tokens in ")
    if not sep or tag in traces:
        raise SystemExit(f"missing prefill or duplicate tag {tag}")
    batches = []
    pending = {}
    for line in text.splitlines():
        if line.startswith(("submit ", "host ")):
            pending.update((k, float(v)) for k, v in re.findall(r"(\w+)=([0-9.]+)", line))
            if line.startswith("host "):
                pending["wait_minus_gpu_us"] = pending["wait_us"] - pending["gpu_us"]
                batches.append(pending)
                pending = {}
    if pending or [b["tokens"] for b in batches] != [511, 1, 511, 1, 511, 1, 463, 1]:
        raise SystemExit(f"unexpected batch sequence for {tag}")
    sums = {k: sum(b[k] for b in batches) / 1000 for k in batches[0] if k.endswith("_us")}
    print(tag, "ms", " ".join(f"{k[:-3]}={v:.2f}" for k, v in sums.items()),
          f"first_wait_minus_gpu={batches[0]['wait_minus_gpu_us']/1000:.2f}", file=sys.stderr)
    traces[tag] = {
        "residency": "Metal residency requested=true" in text,
        "guard": guard.splitlines(),
        "setup_s": float(re.search(r"setup seconds ([0-9.]+)", text)[1]),
        "prompt_s": float(tail.split()[0]),
        "batches": batches,
    }
json.dump(traces, sys.stdout, indent=2)
print()
