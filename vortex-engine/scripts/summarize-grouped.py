"""Summarize one or more directories of three rotated runs each. Exclude run zero (warmup)."""
import json
from pathlib import Path
import re
from statistics import median
import sys

if len(sys.argv) < 2:
    raise SystemExit("usage: summarize-grouped.py RUN_DIR [RUN_DIR ...]")
roots = [Path(arg) for arg in sys.argv[1:]]
times = {}
steps = {}
for mode in ("base", "group", "llama"):
    wall, gpu, setup, steps[mode] = [], [], [], []
    for root in roots:
        for i in range(1, 4):
            tag = f"{mode}{i}"
            guard = (root / f"guard-{tag}.log").read_text()
            if "STOPPED" in guard or "rc 0 " not in guard:
                raise SystemExit(f"Failed guard or incomplete run {tag}")
            text = (root / f"out-{tag}.txt").read_text()
            wall.append(float(re.search(r"prompt of 2000 tokens in ([\d.]+) s", text)[1]))
            if match := re.search(r"^setup seconds ([0-9.]+)", text, re.MULTILINE):
                setup.append(float(match[1]))
            if mode != "llama":
                gpu.append(float(re.search(r'"prefill_gpu_seconds": ([\d.]+)', text)[1]))
            rows = [json.loads(line) for line in text.splitlines() if line.startswith('{"step":')]
            if [r["step"] for r in rows] != list(range(33)):
                raise SystemExit(f"Missing prediction in {tag}")
            steps[mode].append(rows)
    times[mode] = median(wall)
    print(mode, wall, f"median {times[mode]:.6f} s, {2000/times[mode]:.2f} tok/s",
          f"GPU {median(gpu):.6f} s" if gpu else "")
    if len(setup) == len(wall):
        combined = [a + b for a, b in zip(setup, wall)]
        print(f"{mode} setup {median(setup):.6f} s, setup + prompt {median(combined):.6f} s")
print(f"Speedup {times['base']/times['group']:.3f}x, "
      f"wall time saved {100*(1-times['group']/times['base']):.2f}%, "
      f"llama.cpp / grouped throughput {times['group']/times['llama']:.3f}x")
for mode in ("group", "llama"):
    for i, (a, b) in enumerate(zip(steps["base"], steps[mode]), 1):
        diff = [j for j in range(33) if a[j]["top"] != b[j]["top"]]
        delta = max(abs(x["top_logprob"] - y["top_logprob"]) for x, y in zip(a, b))
        print(f"{mode}{i} vs base{i}: top disagreements {diff}, max top log-probability change {delta:.6f}")
