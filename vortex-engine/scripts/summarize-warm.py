"""Validate loaded-model runs and emit per-prompt seconds, including warmups."""
import hashlib
import json
from pathlib import Path
import re
from statistics import median
import sys


def check(ok, message):
    if not ok:
        raise SystemExit(message)


def parse(root, tag, follow, split=False):
    guard = (root / f"guard-{tag}.log").read_text()
    check("STOPPED" not in guard and "rc 0 " in guard, f"guard failed for {tag}")
    text = (root / f"out-{tag}.txt").read_text()
    times = [float(t) for t in re.findall(r"prompt of 2000 tokens in ([\d.]+) s", text)]
    check(len(times) == 4 and min(times) > 0, f"invalid prompt series for {tag}")
    lines = [json.loads(line) for line in text.splitlines() if line.startswith('{"step":')]
    check([row["step"] for row in lines] == list(range(33)), f"missing steps for {tag}")
    predictions = re.findall(r"repeat top (\d+) logprob ([-.\deE+]+)", text)
    check(len(predictions) == 3 and all(
        int(token) == lines[0]["top"] and float(prob) == lines[0]["top_logprob"]
        for token, prob in predictions), f"inconsistent prompt results for {tag}")
    gpu = []
    if tag.startswith("llama"):
        check("offloaded 42/42 layers to GPU" in text, f"partial offload for {tag}")
    else:
        flags = ["residency requested=true", "large Q8 enabled=true", "paired gate enabled=true",
                 "narrow Q8 enabled=true", "token-major attention enabled=true", "fusion enabled=true",
                 "tiles wide=true adaptive=true", "prefill grouped=true delta=true q8=true",
                 "delta rows enabled=" + ("true" if split or tag.startswith("group") else "false")]
        if split:
            flags.append("split Q8 enabled=" + ("true" if tag.startswith("group") else "false"))
        check(all("Metal " + f in text for f in flags), f"wrong options for {tag}")
        check([row["followed"] for row in lines] == follow + [None], f"wrong continuation for {tag}")
        gpu = [json.loads(l)["prefill_gpu_seconds"] for l in text.splitlines()
               if l.startswith('{"prefill_gpu_seconds"')]
        check(len(gpu) == 4 and min(gpu) > 0 and '"kernel":' not in text,
              f"invalid GPU timing for {tag}")
    return dict(wall=times, gpu=gpu, setup=float(re.search(r"setup seconds ([\d.]+)", text)[1]),
                top=[r["top"] for r in lines], top_logprob=[r["top_logprob"] for r in lines],
                earlier_predictions=[[int(t), float(p)] for t, p in predictions],
                guard=guard.splitlines())


if __name__ == "__main__":
    check(len(sys.argv) == 2 or (len(sys.argv) == 3 and sys.argv[2] in ("0", "1")),
          "usage: summarize-warm.py RUN_DIR [SPLIT_Q8 0|1]")
    split = len(sys.argv) == 3 and sys.argv[2] == "1"
    paths = [Path("docs/real-qwen4") / f"{name}-dense-2000.txt" for name in ("ids", "follow")]
    ids, follow = [[int(i) for i in path.read_text().split(",")] for path in paths]
    check(len(ids) == 2000 and len(follow) == 32, "unexpected input lengths")
    order = "group1 base1 llama1 base2 llama2 group2 llama3 group3 base3".split()
    runs = {tag: parse(Path(sys.argv[1]), tag, follow, split) for tag in order}
    for mode in ("base", "group", "llama"):
        wall = [t for tag in sorted(runs) if tag.startswith(mode) for t in runs[tag]["wall"][1:]]
        print(mode, wall, median(wall), 2000 / median(wall), file=sys.stderr)
    for i in range(1, 4):
        base, group, llama = (runs[f"{m}{i}"] for m in ("base", "group", "llama"))
        check(all(base[k] == group[k] for k in ("top", "top_logprob")),
              f"Vortex predictions changed in series {i}")
        print("llama.cpp differences", i, [j for j in range(33) if base["top"][j] != llama["top"][j]],
              file=sys.stderr)
    json.dump(dict(split_q8=split, inputs={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
                   order=order, runs=runs), sys.stdout, indent=2)
    print()
