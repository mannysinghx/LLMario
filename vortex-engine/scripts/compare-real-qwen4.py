"""Stage 5 part E: compare vortex with llama.cpp on the real Qwen4, token by token.

Feeds llama-server the exact prompt ids that crates/engine-server/tests/real_qwen4.rs wrote,
greedy, and reports the matching prefix and the first difference with llama.cpp's top two.
Run llama-server on the CPU with --device none -ngl 0 --no-repack (repacking copies the weights
into memory: on 2026-12-14 it pushed 22 GB to swap, and its kernels chose a different token at
a near-tie).

python3 -I compare-real-qwen4.py <vortex-real.jsonl> <port> <out.json>
"""
import json, sys, urllib.request

src, port, out_path = sys.argv[1], int(sys.argv[2]), sys.argv[3]
results = []
for line in open(src):
    v = json.loads(line)
    body = {
        "prompt": v["prompt_ids"],
        "n_predict": len(v["output_ids"]) or 32,
        "temperature": 0,
        "top_k": 1,
        "n_probs": 2,
        "post_sampling_probs": False,
        "return_tokens": True,
        "cache_prompt": False,
    }
    req = urllib.request.Request(f"http://127.0.0.1:{port}/completion",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=3600))
    ids = r.get("tokens") or [p["id"] for p in r["completion_probabilities"]]
    probs = r["completion_probabilities"]
    mine = v["output_ids"]
    same = 0
    while same < min(len(ids), len(mine)) and ids[same] == mine[same]:
        same += 1
    # The margin between llama.cpp's top two choices at each step (log-probabilities).
    margins = []
    for p in probs:
        top = p.get("top_logprobs") or p.get("top_probs") or []
        if len(top) >= 2:
            a, b = top[0].get("logprob"), top[1].get("logprob")
            if a is not None and b is not None:
                margins.append(a - b)
    at = None
    if same < min(len(ids), len(mine)):
        top = probs[same].get("top_logprobs", [])
        at = {"step": same, "llama": ids[same], "vortex": mine[same],
              "llama_top2": [(t.get("id"), t.get("token"), t.get("logprob")) for t in top]}
    res = {"name": v["name"], "prompt_tokens": len(v["prompt_ids"]),
           "prompt_n_llama": r.get("timings", {}).get("prompt_n"),
           "vortex": len(mine), "llama": len(ids), "matching_prefix": same,
           "first_difference": at, "smallest_margin": min(margins) if margins else None,
           "llama_text": r.get("content"), "vortex_text": v["text"],
           "llama_timings": r.get("timings")}
    results.append(res)
    print(json.dumps({k: res[k] for k in ("name", "vortex", "llama", "matching_prefix",
                                          "first_difference", "smallest_margin")}))
json.dump(results, open(out_path, "w"), indent=1)
