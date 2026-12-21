"""Pool per-dispatch GPU times for both fused implementations."""
import json
import sys
from pathlib import Path
from statistics import median

if len(sys.argv) == 1:
    raise SystemExit("usage: summarize-gates.py RUN_DIR [RUN_DIR ...]")
cases = {}
offsets = None
for directory in map(Path, sys.argv[1:]):
    log = (directory / "guard.log").read_text()
    text = (directory / "gates.txt").read_text()
    if "STOPPED" in log or "rc 0 " not in log or "test result: ok. 1 passed" not in text:
        raise SystemExit(f"incomplete run in {directory}")
    current = [int(v) for v in (directory / "offsets.txt").read_text().split()]
    if len(current) != 4 or (offsets is not None and current != offsets):
        raise SystemExit("inconsistent gate/up offsets")
    offsets = current
    seen = set()
    for line in text.splitlines():
        if not line.startswith("gate "):
            continue
        _, dtype, skew, data = line.split(" ", 3)
        if dtype not in ("Q4_K", "Q5_K") or skew not in ("false", "true"):
            raise SystemExit("unknown configuration")
        key = dtype + (" skewed" if skew == "true" else " balanced")
        baseline, paired = json.loads(data)
        if key in seen or len(baseline) != 20 or len(paired) != 20 or min(baseline + paired) <= 0:
            raise SystemExit(f"invalid samples for {key}")
        cases.setdefault(key, []).append({"baseline_us": baseline, "paired_us": paired})
        seen.add(key)
    if len(seen) != 4:
        raise SystemExit("incomplete gate matrix")
for key, runs in cases.items():
    a, b = (median(t for run in runs for t in run[k]) for k in ("baseline_us", "paired_us"))
    print(f"{key}: {a:.2f} -> {b:.2f} us, {100*(1-b/a):.2f}% less time", file=sys.stderr)
json.dump({"gate_up_offsets": offsets, "cases": cases}, sys.stdout, indent=2)
print()
