"""Stage 5 part E: llama.cpp's top five log-probabilities at each of the first 23 steps of the
text-colours prompt, for a step-by-step comparison with
crates/engine-backend/tests/real_logits.rs.

python3 -I steps-real-qwen4.py <vortex-real.jsonl> <port> <out.json>
"""
import json, sys, urllib.request
src, port, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
v = [json.loads(l) for l in open(src)][2]
assert v["name"] == "text-colours"
body = {"prompt": v["prompt_ids"], "n_predict": 23, "temperature": 0, "top_k": 1,
        "n_probs": 5, "post_sampling_probs": False, "return_tokens": True, "cache_prompt": False}
req = urllib.request.Request(f"http://127.0.0.1:{port}/completion", data=json.dumps(body).encode(),
                             headers={"Content-Type": "application/json"})
r = json.load(urllib.request.urlopen(req, timeout=3600))
json.dump({"tokens": r.get("tokens"), "probs": r["completion_probabilities"]}, open(out, "w"))
print("steps", len(r["completion_probabilities"]), "tokens", r.get("tokens"))
