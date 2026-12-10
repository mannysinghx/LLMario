#!/usr/bin/env python3
"""Check that thinking controls sent to LLMario's gateway reach the engine.

Usage: thinking_control.py [base_url] [model] > out.jsonl
Sends one fixed question (seed 1, temperature 0) with each control and records the reasoning
and answer lengths, token counts and speed. Standard library only.
"""
import json, sys, time, urllib.request, urllib.error

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:11617"
MODEL = sys.argv[2] if len(sys.argv) > 2 else "qwen4-35b-a3b-q4"
QUESTION = "A train leaves at 14:10 and arrives at 16:45. How long is the journey? Answer in one sentence."

CASES = [
    ("default", {}),
    ("chat_template_kwargs.enable_thinking=false", {"chat_template_kwargs": {"enable_thinking": False}}),
    ("enable_thinking=false", {"enable_thinking": False}),
    ("reasoning_effort=none", {"reasoning_effort": "none"}),
    ("reasoning_effort=off", {"reasoning_effort": "off"}),
    ("reasoning_effort=low", {"reasoning_effort": "low"}),
    ("reasoning_effort=high", {"reasoning_effort": "high"}),
    ("reasoning_effort=medium", {"reasoning_effort": "medium"}),
    ("reasoning_effort=none + kwargs.enable_thinking=true", {"reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": True}}),
    ("enable_thinking='no' (invalid)", {"enable_thinking": "no"}),
    ("chat_template_kwargs.messages (reserved)", {"chat_template_kwargs": {"messages": "x"}}),
]

for name, extra in CASES:
    body = {"model": MODEL, "messages": [{"role": "user", "content": QUESTION}],
            "max_tokens": 600, "seed": 1, "temperature": 0, **extra}
    req = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t = time.time()
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            status, v = r.status, json.load(r)
    except urllib.error.HTTPError as e:
        status, v = e.code, json.load(e)
    row = {"case": name, "sent": extra, "status": status, "seconds": round(time.time() - t, 2)}
    if status == 200:
        m = v["choices"][0]["message"]
        reasoning = m.get("reasoning_content") or m.get("reasoning") or ""
        row.update(reasoning_chars=len(reasoning), answer=m.get("content") or "",
                   finish=v["choices"][0].get("finish_reason"),
                   completion_tokens=v["usage"]["completion_tokens"],
                   prompt_tokens=v["usage"]["prompt_tokens"],
                   tokens_per_second=(v.get("timings") or {}).get("predicted_per_second"))
    else:
        row["error"] = v.get("error")
    print(json.dumps(row), flush=True)
