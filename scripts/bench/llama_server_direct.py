#!/usr/bin/env python3
"""Start llama-server with one set of flags, measure load time, memory and speed, then stop it.

For checking a model on llama.cpp directly, outside LLMario (first used for Qwen4-35B-A3B).
Local only: the server listens on 127.0.0.1 on an unused port and is stopped at the end.

  LLAMA_SERVER=/path/to/llama-server MODEL=/path/to/model.gguf CORPUS=/path/to/text.txt \
    scripts/bench/llama_server_direct.py <label> <context> <prompt sizes in tokens, comma separated> -- <extra server flags...>

Environment: OUT (folder for the engine log, default: current folder), MAX_TOKENS (default 256),
TEMPLATE_KWARGS (JSON for chat_template_kwargs, default {"enable_thinking": false}).
CORPUS is any long text file; prompts are cut from it at about 3.6 characters per token.
Prints one JSON line per request. Memory is /usr/bin/footprint (macOS) and RSS.
Check that the machine is free first (memory, swap, load): the numbers mean little otherwise.
"""
import json, os, re, socket, subprocess, sys, time, urllib.request

SERVER = os.environ["LLAMA_SERVER"]
MODEL = os.environ["MODEL"]
OUT = os.environ.get("OUT", os.getcwd())


def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


def footprint(pid):
    """phys_footprint in GiB from /usr/bin/footprint, and RSS from ps."""
    fp = None
    try:
        t = subprocess.run(["/usr/bin/footprint", "-p", str(pid)], capture_output=True, text=True, timeout=60).stdout
        m = re.search(r"Footprint:\s*([\d.]+)\s*(KB|MB|GB)", t)
        if m:
            v = float(m.group(1)); u = m.group(2)
            fp = v / {"KB": 1048576, "MB": 1024, "GB": 1}[u]
    except Exception as e:  # noqa
        fp = None
    rss = int(subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True).stdout or 0) / 1048576
    return fp, rss


def swap_used_gb():
    t = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    m = re.search(r"used = ([\d.]+)M", t)
    return float(m.group(1)) / 1024 if m else None


def post(port, path, body, timeout=3600):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def main():
    label, ctx, sizes = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")]
    extra = sys.argv[sys.argv.index("--") + 1:]
    kwargs = json.loads(os.environ.get("TEMPLATE_KWARGS", '{"enable_thinking": false}'))
    max_tokens = int(os.environ.get("MAX_TOKENS", "256"))
    corpus = open(os.environ["CORPUS"]).read()
    port = free_port()
    log = open(os.path.join(OUT, f"{label}.log"), "w")
    cmd = [SERVER, "--model", MODEL, "--host", "127.0.0.1", "--port", str(port), "--alias", "q4",
           "--ctx-size", ctx, "--parallel", "1", "--n-gpu-layers", "999", "--jinja", "--no-webui"] + extra
    print("CMD", " ".join(cmd[1:]).replace(MODEL, "<model>"), flush=True)
    swap0 = swap_used_gb()
    t0 = time.time()
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    try:
        ready = False
        while time.time() - t0 < 900:
            if p.poll() is not None:
                break
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    if r.status == 200:
                        ready = True; break
            except Exception:
                time.sleep(0.5)
        if not ready:
            print(json.dumps({"label": label, "error": "server did not become ready", "exit": p.poll()}))
            return 1
        load_s = time.time() - t0
        fp, rss = footprint(p.pid)
        print(json.dumps({"label": label, "event": "loaded", "load_s": round(load_s, 1),
                          "footprint_gib": fp and round(fp, 2), "rss_gib": round(rss, 2)}), flush=True)
        for n in sizes:
            chars = int(n * 3.6)
            doc = (corpus * (chars // len(corpus) + 1))[:chars]
            # A different first line per request so nothing is reused from the prompt cache.
            user = (f"[run {label} size {n} at {time.time():.0f}]\n" + doc +
                    "\n\nWrite a 200-word summary of the text above, then list three risks it mentions.")
            body = {"model": "q4", "messages": [{"role": "user", "content": user}], "max_tokens": max_tokens,
                    "temperature": 0, "stream": False, "cache_prompt": False, "chat_template_kwargs": kwargs}
            t1 = time.time()
            try:
                r = post(port, "/v1/chat/completions", body)
            except Exception as e:
                print(json.dumps({"label": label, "target_prompt": n, "error": str(e)[:300]}), flush=True)
                continue
            tm = r.get("timings", {})
            msg = r["choices"][0]["message"]
            fp, rss = footprint(p.pid)
            print(json.dumps({
                "label": label, "target_prompt": n, "prompt_tokens": tm.get("prompt_n"),
                "prefill_tok_s": tm.get("prompt_per_second") and round(tm["prompt_per_second"], 1),
                "gen_tokens": tm.get("predicted_n"),
                "decode_tok_s": tm.get("predicted_per_second") and round(tm["predicted_per_second"], 1),
                "draft_n": tm.get("draft_n"), "draft_accepted": tm.get("draft_n_accepted"),
                "wall_s": round(time.time() - t1, 1), "footprint_gib": fp and round(fp, 2),
                "rss_gib": round(rss, 2), "swap_used_gb": round(swap_used_gb() or 0, 2),
                "reasoning_chars": len(msg.get("reasoning_content") or ""),
                "finish": r["choices"][0].get("finish_reason"),
                "reply_head": (msg.get("content") or "")[:110].replace("\n", " "),
            }), flush=True)
        print(json.dumps({"label": label, "event": "done", "swap_before_gb": round(swap0 or 0, 2),
                          "swap_after_gb": round(swap_used_gb() or 0, 2)}), flush=True)
        return 0
    finally:
        p.terminate()
        try:
            p.wait(timeout=60)
        except Exception:
            p.kill()
        log.close()


if __name__ == "__main__":
    sys.exit(main())
