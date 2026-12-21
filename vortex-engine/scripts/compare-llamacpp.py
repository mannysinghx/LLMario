#!/usr/bin/env python3
"""Compares a vortex-engine backend (the CPU reference by default) with llama.cpp on a real model file, by hand.

Not part of CI: it needs a model file and llama.cpp (llama-server, llama-tokenize) on the PATH.

    scripts/compare-llamacpp.py --model <file.gguf> [--port 18177] [--predict 24]
        [--simd neon|scalar] [--kv f16|f32] [--backend cpu|metal|vulkan]

Start the reference first, on the same model:

    llama-server -m <file.gguf> --host 127.0.0.1 --port 18177 -ngl 99 -c 512 --no-webui \
        -np 1 -b 64 -ub 1 -fa off -ctk f32 -ctv f32

Each option removes one place where llama.cpp itself rounds, so that what is left is the
arithmetic this comparison is about (all measured 2026-12-10, llama.cpp build 11146):

  -ngl 99              its GPU path multiplies quantised weights by floating-point activations,
                       as vortex-engine does. Its CPU path first rounds the activations to
                       8 bits, which moved SmolLM2-1.7B's log-probabilities by up to about 1.
  -ub 1 (and -np 1)    one token per graph. With several tokens in a graph its GPU path decodes
                       the weights to half floats first: up to 0.09 on Qwen2.5-0.5B.
  -fa off, -ctk/-ctv   attention and stored keys and values in 32-bit floats.

Against that reference, run this script with --kv f32 for the closest comparison. Largest
differences seen over four prompts and 25 steps each, with identical generated tokens:

                          --kv f32    --kv f16 (the engine's default storage)
  SmolLM2-1.7B  Q4_K_M    0.0004      0.006
  Qwen2.5-0.5B  Q4_K_M    0.0006      0.014

For each of a few prompts the script asks both engines for a greedy continuation and for the
log-probabilities of the most likely tokens at every step. It reports, per prompt:

  - whether the generated token ids are identical, for as many steps as the reference
    generated (it stops at an end-of-text token);
  - the largest difference between the two engines' log-probabilities over the tokens both list.

A misread weight format or a wrong rotary convention shows up as differences of order 1 and as
different text.

Exit status: 0 if every prompt's tokens match and the largest difference is below --tolerance.
"""

import argparse
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

PROMPTS = [
    "The capital of France is Paris. The capital of Germany is",
    "def fibonacci(n):\n    if n < 2:\n        return n\n    return",
    "Once upon a time, in a small village by the sea, there lived an old fisherman who",
    "1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,",
]


def post(port, path, body):
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.load(response)


def reference(port, tokens, predict, top):
    """[(chosen id, {id: logprob})] for the prompt's last token and each generated token."""
    answer = post(
        port,
        "/completion",
        {
            "prompt": tokens,
            "n_predict": predict + 1,
            "temperature": 0.0,
            "top_k": 0,
            "n_probs": top,
            "cache_prompt": False,
        },
    )
    steps = []
    for item in answer["completion_probabilities"]:
        steps.append((item["id"], {t["id"]: t["logprob"] for t in item["top_logprobs"]}))
    return steps


def ours(binary, model, tokens, predict, top, simd, kv, backend):
    out = subprocess.run(
        [binary, "--model", model, "--tokens", ",".join(map(str, tokens)),
         "--predict", str(predict), "--top", str(top), "--simd", simd, "--kv", kv, "--backend", backend],
        check=True, capture_output=True, text=True,
    ).stdout
    steps = []
    for line in out.splitlines():
        fields = line.split()
        probs = {int(f.split(":")[0]): float(f.split(":")[1]) for f in fields[2:]}
        steps.append((int(fields[1]), probs))
    return steps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--port", type=int, default=18177)
    parser.add_argument("--predict", type=int, default=24)
    parser.add_argument("--top", type=int, default=5)
    parser.add_argument("--simd", default="neon")
    parser.add_argument("--kv", default="f16", choices=["f16", "f32"])
    parser.add_argument("--backend", default="cpu", choices=["cpu", "metal", "vulkan"])
    parser.add_argument("--tolerance", type=float, default=0.02)
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    binary = root / "target" / "release" / "examples" / "real_model"
    if not binary.exists():
        sys.exit("build it first: cargo build --release -p engine-backend --example real_model")

    worst, all_match = 0.0, True
    for prompt in PROMPTS:
        tokens = post(args.port, "/tokenize", {"content": prompt, "add_special": True})["tokens"]
        want = reference(args.port, tokens, args.predict, args.top)
        got = ours(str(binary), args.model, tokens, args.predict, args.top, args.simd, args.kv, args.backend)
        # The reference stops at an end-of-text token (reporting it or not, by version); this
        # engine's example program has no stop rule. Compare the steps the reference took.
        want_ids = [s[0] for s in want]
        got_ids = [s[0] for s in got][: len(want_ids)]
        same = want_ids == got_ids and len(want_ids) > 0
        # Compare log-probabilities while the two continuations are still the same text.
        diff, compared = 0.0, 0
        for (wid, wp), (gid, gp) in zip(want, got):
            for token in wp.keys() & gp.keys():
                diff = max(diff, abs(wp[token] - gp[token]))
                compared += 1
            if wid != gid:
                break
        worst = max(worst, diff)
        all_match &= same
        print(f"prompt of {len(tokens)} tokens: generated ids "
              f"{'identical' if same else 'DIFFER'} ({len(got_ids)} steps); "
              f"largest log-probability difference {diff:.5f} over {compared} values")
        if not same:
            print("  llama.cpp:", want_ids)
            print("  vortex:   ", got_ids)
    print(f"largest difference overall: {worst:.5f} (tolerance {args.tolerance})")
    sys.exit(0 if all_match and worst <= args.tolerance else 1)


if __name__ == "__main__":
    main()
