"""Pool synchronized Metal projection measurements from bench-matmul.sh."""
import json
import sys
from pathlib import Path
from statistics import median

if len(sys.argv) < 2:
    raise SystemExit("usage: summarize-matmul.py RUN_DIR [RUN_DIR ...]")

results = {}
for arg in sys.argv[1:]:
    root = Path(arg)
    for engine in ("ggml", "vortex"):
        guard = (root / f"guard-{engine}.log").read_text()
        if "STOPPED" in guard or "rc 0 " not in guard:
            raise SystemExit(f"incomplete {engine} run at {root}")
    names = set()
    for line in (root / "ggml.txt").read_text().splitlines():
        name, dtype, cols, rows, experts, offset, *times = line.split()
        meta = [dtype, int(cols), int(rows), int(experts), int(offset)]
        row = results.setdefault(name, {"tensor": meta, "ggml": []})
        if row["tensor"] != meta or len(times) != 15 or name in names:
            raise SystemExit(f"invalid reference for {name}")
        row["ggml"].append(list(map(float, times)))
        names.add(name)
    if len(names) != 9 or names != results.keys():
        raise SystemExit("inconsistent projection set")
    seen = set()
    for line in (root / "vortex.txt").read_text().splitlines():
        if not line.startswith("projection "):
            continue
        _, kernel, name, error, samples = line.split(" ", 4)
        times = json.loads(samples)
        if len(times) != 15 or (name, kernel) in seen or not float(error) < 0.01:
            raise SystemExit(f"invalid Vortex result for {name}")
        seen.add((name, kernel))
        row = results[name]
        row.setdefault(kernel, []).append(times)
        row.setdefault("relative_L2", []).append(float(error))
    # Older runs contain only the wide baseline and one narrow comparison.
    large = {name for name, kernel in seen if kernel == "LargeQ8"}
    if large and large != {"blk.0.attn_qkv_gate.weight", "blk.0.ssm_out.weight"}:
        raise SystemExit("incomplete large Q8 comparison")
    if len(seen) != 10 + len(large) or {name for name, _ in seen} != names:
        raise SystemExit("missing Vortex results")

for name, row in results.items():
    for kernel, runs in row.items():
        if kernel in ("tensor", "relative_L2"):
            continue
        if len(runs) != len(sys.argv) - 1:
            raise SystemExit(f"missing samples for {kernel}")
        elapsed = median(t for run in runs for t in run)
        print(f"{name} {kernel} {elapsed:.2f} us", file=sys.stderr)
json.dump(results, sys.stdout, indent=2)
print()
