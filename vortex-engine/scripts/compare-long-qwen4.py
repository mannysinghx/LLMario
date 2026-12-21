"""Stage 6 part E: the real Qwen4 past 2,048 tokens, vortex against llama.cpp.

  llama   <vortex.jsonl> <port> <llama.json>
      Feeds llama-server (b13132, CPU only, --no-repack) the exact prompt ids that
      crates/engine-server/tests/real_qwen4.rs wrote, greedy, for as many steps, and keeps its
      tokens and top five log-probabilities at each step. Writes <llama.json>; prints the
      matching prefix with vortex's greedy tokens.
  steps   <llama.json> <name> <vortex-steps.txt>
      Compares llama.cpp's per-step log-probabilities for prompt <name> with those of
      crates/engine-backend/tests/real_logits.rs (its output, fed llama.cpp's tokens to follow).
  ids     <vortex.jsonl> <name> <prompt-ids-out> <llama.json> <follow-ids-out>
      Writes the prompt ids and llama.cpp's tokens as comma-separated files for real_logits.

python3 -I scripts/compare-long-qwen4.py <command> ...
"""
import json, sys, urllib.request


def llama(src, port, out):
    results = []
    for line in open(src):
        v = json.loads(line)
        body = {"prompt": v["prompt_ids"], "n_predict": max(len(v["output_ids"]), 1),
                "temperature": 0, "top_k": 1, "n_probs": 5, "post_sampling_probs": False,
                "return_tokens": True, "cache_prompt": False}
        req = urllib.request.Request(f"http://127.0.0.1:{port}/completion",
                                     data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        r = json.load(urllib.request.urlopen(req, timeout=7200))
        ids = r.get("tokens") or [p["id"] for p in r["completion_probabilities"]]
        mine = v["output_ids"]
        same = 0
        while same < min(len(ids), len(mine)) and ids[same] == mine[same]:
            same += 1
        res = {"name": v["name"], "prompt_tokens": len(v["prompt_ids"]), "tokens": ids,
               "vortex_tokens": mine, "matching_prefix": same, "text": r.get("content"),
               "vortex_text": v["text"], "probs": r["completion_probabilities"],
               "timings": r.get("timings")}
        results.append(res)
        print(json.dumps({"name": v["name"], "prompt": len(v["prompt_ids"]),
                          "vortex": len(mine), "llama": len(ids), "matching_prefix": same,
                          "llama_text": r.get("content"), "vortex_text": v["text"]}))
    json.dump(results, open(out, "w"), indent=1)


def steps(llama_json, name, vortex_steps):
    run = next(r for r in json.load(open(llama_json)) if r["name"] == name)
    mine = [json.loads(l) for l in open(vortex_steps) if l.startswith('{"step"')]
    diffs, splits, closest = [], [], (None, 1e9)
    for s, p in zip(mine, run["probs"]):
        top = p.get("top_logprobs") or []
        chosen = run["tokens"][s["step"]]
        if s["top"] != chosen:
            splits.append({"step": s["step"], "llama": [(t["id"], t["logprob"]) for t in top[:2]],
                           "vortex": [(s["top"], s["top_logprob"]), (s["second"], s["second_logprob"])]})
            continue
        diffs.append(abs(s["top_logprob"] - top[0]["logprob"]))
        if s["gap"] < closest[1]:
            gap = top[0]["logprob"] - top[1]["logprob"] if len(top) > 1 else None
            closest = (s["step"], s["gap"], gap)
    print(json.dumps({"name": name, "steps": len(mine), "same_top": len(diffs),
                      "chosen_logprob_diff_mean": sum(diffs) / len(diffs) if diffs else None,
                      "chosen_logprob_diff_max": max(diffs) if diffs else None,
                      "closest_vortex_gap": closest, "splits": splits}))


def ids(src, name, prompt_out, llama_json, follow_out):
    v = next(json.loads(l) for l in open(src) if json.loads(l)["name"] == name)
    run = next(r for r in json.load(open(llama_json)) if r["name"] == name)
    open(prompt_out, "w").write(",".join(map(str, v["prompt_ids"])))
    open(follow_out, "w").write(",".join(map(str, run["tokens"])))


{"llama": llama, "steps": steps, "ids": ids}[sys.argv[1]](*sys.argv[2:])
