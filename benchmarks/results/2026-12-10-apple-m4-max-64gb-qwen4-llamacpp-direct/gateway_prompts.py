import json, sys, time, urllib.request, urllib.error
BASE, MODEL, CORPUS = sys.argv[1], sys.argv[2], sys.argv[3]
def post(body, timeout=900):
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r: return r.status, json.loads(r.read()), time.time() - t
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}"), time.time() - t
def show(name, body):
    st, j, dt = post(body); out = {"test": name, "http": st, "wall_s": round(dt, 1)}
    if "error" in j: out["error"] = j["error"]
    elif "choices" in j:
        m = j["choices"][0]["message"]; tm = j.get("timings", {})
        out.update(finish=j["choices"][0].get("finish_reason"), usage=j.get("usage"), decode_tok_s=tm.get("predicted_per_second") and round(tm["predicted_per_second"], 1),
                   prefill_tok_s=tm.get("prompt_per_second") and round(tm["prompt_per_second"], 1), draft=[tm.get("draft_n"), tm.get("draft_n_accepted")],
                   reasoning_chars=len(m.get("reasoning_content") or ""), content=(m.get("content") or "")[:120].replace("\n", " "))
    else: out["raw"] = json.dumps(j)[:300]
    print(json.dumps(out), flush=True)
mode = sys.argv[4]
if mode == "think":
    q = [{"role": "user", "content": "A train leaves at 09:40 and arrives at 13:05. It stops for 12 minutes on the way. How long is it moving? Answer in minutes."}]
    base = {"model": MODEL, "messages": q, "max_tokens": 600, "temperature": 0, "seed": 1}
    show("t0_default", dict(base)); show("t0_default_again", dict(base))
    show("t0_kwargs_thinking_false", dict(base, chat_template_kwargs={"enable_thinking": False}))
    show("t0_reasoning_effort_off", dict(base, reasoning_effort="off"))
else:
    corpus = open(CORPUS).read()
    for n in [int(x) for x in mode.split(",")]:
        chars = int(n * 3.6); doc = (corpus * (chars // len(corpus) + 1))[:chars]
        show(f"prompt_{n}", {"model": MODEL, "max_tokens": 256, "temperature": 0, "messages": [{"role": "user", "content": f"[size {n} at {time.time():.0f}]\n" + doc + "\n\nWrite a 200-word summary of the text above, then list three risks it mentions."}]})
