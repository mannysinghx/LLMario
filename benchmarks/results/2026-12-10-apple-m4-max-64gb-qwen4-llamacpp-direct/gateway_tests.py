import json, sys, time, urllib.request, urllib.error
BASE = sys.argv[1]; MODEL = sys.argv[2]
def post(body, stream=False, timeout=600):
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read().decode()
            return r.status, raw, time.time() - t
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(), time.time() - t
def show(name, body):
    st, raw, dt = post(body)
    out = {"test": name, "http": st, "wall_s": round(dt, 1)}
    try:
        j = json.loads(raw)
        if "error" in j: out["error"] = j["error"]
        else:
            m = j["choices"][0]["message"]; tm = j.get("timings", {})
            out.update(finish=j["choices"][0].get("finish_reason"), usage=j.get("usage"),
                       decode_tok_s=tm.get("predicted_per_second") and round(tm["predicted_per_second"], 1),
                       prefill_tok_s=tm.get("prompt_per_second") and round(tm["prompt_per_second"], 1),
                       draft=[tm.get("draft_n"), tm.get("draft_n_accepted")],
                       reasoning_chars=len(m.get("reasoning_content") or ""), content=(m.get("content") or "")[:160].replace("\n", " "),
                       tool_calls=m.get("tool_calls"))
    except Exception as e:
        out["raw"] = raw[:300]
    print(json.dumps(out), flush=True); return out
q = [{"role": "user", "content": "What is 17 * 23? Answer with the number only."}]
show("default", {"model": MODEL, "messages": q, "max_tokens": 400})
show("kwargs_enable_thinking_false", {"model": MODEL, "messages": q, "max_tokens": 400, "chat_template_kwargs": {"enable_thinking": False}})
show("reasoning_effort_low", {"model": MODEL, "messages": q, "max_tokens": 400, "reasoning_effort": "low"})
show("reasoning_effort_off", {"model": MODEL, "messages": q, "max_tokens": 400, "reasoning_effort": "off"})
show("sampling_nonthinking", {"model": MODEL, "messages": q, "max_tokens": 400, "temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5})
show("system_no_think", {"model": MODEL, "messages": [{"role": "system", "content": "/no_think"}] + q, "max_tokens": 400})
tools = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
show("tools", {"model": MODEL, "messages": [{"role": "user", "content": "What is the weather in Paris right now?"}], "max_tokens": 400, "tools": tools})
show("json_object", {"model": MODEL, "messages": [{"role": "user", "content": "Give a JSON object with keys a and b, both integers."}], "max_tokens": 400, "response_format": {"type": "json_object"}})
# multi-turn: second request repeats the first turn, to see the prompt cache
hist = [{"role": "user", "content": "Name three primary colours, one per line."}]
a = show("turn1", {"model": MODEL, "messages": hist, "max_tokens": 300})
hist += [{"role": "assistant", "content": a.get("content", "")}, {"role": "user", "content": "Now name three secondary colours."}]
show("turn2", {"model": MODEL, "messages": hist, "max_tokens": 300})
# streaming
req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps({"model": MODEL, "messages": q, "max_tokens": 300, "stream": True}).encode(), headers={"Content-Type": "application/json"})
t = time.time(); first = None; n_r = n_c = 0; usage = None; done = False
with urllib.request.urlopen(req, timeout=600) as r:
    for line in r:
        line = line.decode().strip()
        if not line.startswith("data:"): continue
        d = line[5:].strip()
        if d == "[DONE]": done = True; break
        j = json.loads(d)
        if j.get("usage"): usage = j["usage"]
        for c in j.get("choices", []):
            dl = c.get("delta", {})
            if dl.get("reasoning_content"): n_r += 1; first = first or time.time() - t
            if dl.get("content"): n_c += 1; first = first or time.time() - t
print(json.dumps({"test": "stream", "first_token_s": first and round(first, 2), "reasoning_chunks": n_r, "content_chunks": n_c, "usage": usage, "done": done, "wall_s": round(time.time() - t, 1)}))
