#!/usr/bin/env python3
"""Speed of `vortex serve` and of llama.cpp's `llama-server` on the same model and requests.

By hand, not part of CI: it needs a model file, its tokenizer.json, a release build of
`vortex` and llama.cpp's `llama-server` on the PATH.

    cargo build --release -p engine-cli
    scripts/bench-llamacpp.py --model <file.gguf> --tokenizer <tokenizer.json>
        [--backends gpu,cpu] [--repeats 2] [--system-tokens 4000] [--max-tokens 128]
        [--parallel 8] [--out results.json] [--vortex target/release/vortex]

Both engines are driven the same way: over HTTP on a loopback port, through
`/v1/chat/completions` with `stream: true` and temperature 0. The script starts each server
itself (on a port the system picks), sends the workloads below, reads the process's memory
with /usr/bin/footprint, and stops it. The engines take turns (vortex, llama.cpp, vortex, ...)
so that a change in the machine's load falls on both.

Workloads, each with a system prompt nothing has seen before unless it says otherwise:

  single       one request: a system prompt of --system-tokens tokens, a short question.
               Prompt speed = prompt tokens / time to the first token; decode speed = the
               tokens after the first / the time they took.
  shared       --parallel requests at once, one system prompt of --system-tokens tokens,
               each its own question. The multi-agent case: what matters is the wall time and
               how long each waits for its first token.
  shared-again the same again with new questions, the system prompt now in the engine's cache.
  short        --parallel requests at once, each a short prompt of its own: decode throughput
               with nothing to share.

llama.cpp runs as shipped, with only what the workload needs: `-np <parallel>` slots and a
context of `parallel * per-request context`; `-ngl 99` for the GPU and `-ngl 0` for the CPU.
vortex runs with `--context <per-request context> --parallel <parallel>` and its defaults. For a
like-for-like memory figure give vortex as much KV memory as llama.cpp's context holds, with
`--vortex-arg=--kv-memory-mb --vortex-arg=<MB>` (its default is 1,024 MB whatever the context).

Speed numbers mean something only on a free machine: check first that compute scales across
processes and that memory is not under pressure (see docs/PROGRESS.md, "After Phase 4").
"""

import argparse
import http.client
import json
import os
import re
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def system_prompt(variant, lines):
    """Numbered rules, each different, different again for each `variant`."""
    text = [f"You are the operator's assistant (shift {variant}). Follow every rule below."]
    for n in range(1, lines + 1):
        a, b = (n * 7919 + variant * 31) % 100, (n * 104_729 + variant * 17) % 1000
        text.append(f"Rule {n}: queue {a} is served before item {b}.")
    return "\n".join(text) + "\n"


class Server:
    """One engine's server, as a child process in a session of its own."""

    def __init__(self, engine, backend, args):
        self.engine, self.backend = engine, backend
        per_request = args.context
        if engine == "vortex":
            self.port = None
            cmd = [args.vortex, "serve", "--model", args.model, "--tokenizer", args.tokenizer,
                   "--backend", {"gpu": args.vortex_gpu, "cpu": "cpu"}[backend],
                   "--context", str(per_request), "--parallel", str(args.parallel),
                   "--port", "0", "--log-level", "warn"] + args.vortex_arg
        else:
            self.port = free_port()
            cmd = ["llama-server", "-m", args.model, "--host", "127.0.0.1", "--port", str(self.port),
                   "-ngl", {"gpu": "99", "cpu": "0"}[backend], "-np", str(args.parallel),
                   "-c", str(per_request * args.parallel), "--no-webui"] + args.llama_arg
        self.cmd = cmd
        self.log = open(os.path.join(args.logs, f"{engine}-{backend}.log"), "ab")
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=self.log, start_new_session=True)
        try:
            self._wait_ready()
        except BaseException:
            self.stop()
            raise

    def _wait_ready(self):
        deadline = time.monotonic() + 300
        if self.engine == "vortex":
            # It prints where it listens once the model is loaded.
            while True:
                line = self.proc.stdout.readline().decode()
                if not line:
                    raise RuntimeError(f"vortex exited before listening; see {self.log.name}")
                found = re.search(r"listening on http://127\.0\.0\.1:(\d+)", line)
                if found:
                    self.port = int(found.group(1))
                    break
        threading.Thread(target=self._drain, daemon=True).start()
        while True:
            if self.proc.poll() is not None:
                raise RuntimeError(f"{self.engine} exited while starting; see {self.log.name}")
            try:
                conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
                conn.request("GET", "/health")
                if conn.getresponse().status == 200:
                    return
            except OSError:
                pass
            if time.monotonic() > deadline:
                raise RuntimeError(f"{self.engine} was not ready in 5 minutes")
            time.sleep(0.2)

    def _drain(self):
        for line in self.proc.stdout:
            self.log.write(line)

    def footprint_mib(self):
        """Physical footprint now and at its peak, as /usr/bin/footprint reports them."""
        out = subprocess.run(["/usr/bin/footprint", str(self.proc.pid)], capture_output=True, text=True).stdout
        unit = {"B": 1 / (1 << 20), "KB": 1 / 1024, "MB": 1, "GB": 1024}

        def read(pattern):
            found = re.search(pattern + r"\s*([\d.]+)\s*(B|KB|MB|GB)", out)
            return round(float(found.group(1)) * unit[found.group(2)], 1) if found else None

        return {"now": read(r"Footprint:"), "peak": read(r"phys_footprint_peak:")}

    def stop(self):
        if self.proc.poll() is None:
            os.killpg(self.proc.pid, signal.SIGTERM)
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait()
        self.log.close()
        return self.proc.returncode

    def tokens_in(self, text):
        """llama-server only: how many tokens `text` is."""
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        conn.request("POST", "/tokenize", json.dumps({"content": text}), {"Content-Type": "application/json"})
        return len(json.loads(conn.getresponse().read())["tokens"])

    def chat(self, system, question, max_tokens, start=None):
        """One streamed request. Times are seconds from when it was sent."""
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": question}]
        body = json.dumps({"messages": messages, "max_tokens": max_tokens, "temperature": 0, "stream": True,
                           "stream_options": {"include_usage": True}})
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=1800)
        if start is not None:
            start.wait()
        sent = time.perf_counter()
        conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"{self.engine}: HTTP {response.status}: {response.read()[:300]!r}")
        first = last = None
        pieces, text, usage, timings, finish = 0, [], None, None, None
        for raw in response:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            event = json.loads(line[5:])
            now = time.perf_counter() - sent
            usage = event.get("usage") or usage
            timings = event.get("timings") or timings
            for choice in event.get("choices", []):
                finish = choice.get("finish_reason") or finish
                piece = choice.get("delta", {}).get("content")
                if piece:
                    first = now if first is None else first
                    last = now
                    pieces += 1
                    text.append(piece)
        done = time.perf_counter() - sent
        usage = usage or {}
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        if cached is None and timings:
            cached = timings.get("cache_n")
        return {"sent_at": sent, "first": first, "last": last, "done": done, "pieces": pieces,
                "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
                "cached_tokens": cached, "finish": finish, "text": "".join(text)}


def together(server, requests, max_tokens):
    """Sends `requests` ((system, question) pairs) at the same moment; returns results and the wall time."""
    start = threading.Barrier(len(requests))
    results = [None] * len(requests)
    errors = []

    def one(i, system, question):
        try:
            results[i] = server.chat(system, question, max_tokens, start)
        except Exception as e:  # noqa: BLE001 - reported below
            errors.append(e)

    threads = [threading.Thread(target=one, args=(i, s, q)) for i, (s, q) in enumerate(requests)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    began = min(r["sent_at"] for r in results)
    wall = max(r["sent_at"] + r["done"] for r in results) - began
    return results, wall


def summary(results, wall):
    completion = sum(r["completion_tokens"] or r["pieces"] for r in results)
    firsts = [r["first"] for r in results if r["first"] is not None]
    out = {
        "requests": len(results),
        "wall_s": round(wall, 3),
        "prompt_tokens": sum(r["prompt_tokens"] or 0 for r in results),
        "cached_tokens": sum(r["cached_tokens"] or 0 for r in results),
        "completion_tokens": completion,
        "generated_per_s": round(completion / wall, 1),
        "first_token_s": {"min": round(min(firsts), 3), "median": round(statistics.median(firsts), 3),
                          "max": round(max(firsts), 3)} if firsts else None,
        "finish": sorted({str(r["finish"]) for r in results}),
    }
    if len(results) == 1:
        r = results[0]
        tokens = r["completion_tokens"] or r["pieces"]
        if r["first"]:
            out["prompt_per_s"] = round((r["prompt_tokens"] or 0) / r["first"], 1)
        if r["first"] is not None and r["last"] is not None and tokens > 1 and r["last"] > r["first"]:
            out["decode_per_s"] = round((tokens - 1) / (r["last"] - r["first"]), 1)
    return out


def run(engine, backend, args, lines, repeat):
    """One server's life: the four workloads, its memory, its exit."""
    server = Server(engine, backend, args)
    try:
        n, base = args.parallel, repeat * 10
        # Each question is its own, and asks for more text than --max-tokens allows.
        question = "Request {}. Recite the rules in order, one per line, starting from rule 1, and do not stop."
        out = {"engine": engine, "backend": backend, "repeat": repeat, "command": " ".join(server.cmd)}
        res = server.chat(system_prompt(base + 1, lines), question.format(3), args.max_tokens)
        out["single"] = summary([res], res["done"])
        out["sample"] = res["text"][:160]
        shared = system_prompt(base + 2, lines)
        out["shared"] = summary(*together(server, [(shared, question.format(10 + i)) for i in range(n)], args.max_tokens))
        out["shared-again"] = summary(*together(server, [(shared, question.format(50 + i)) for i in range(n)], args.max_tokens))
        # A system line of its own for each: llama.cpp's template adds a default one otherwise,
        # and the two engines would be given prompts of different lengths.
        short = [(f"You are counter number {i + 1}.",
                  f"Count upwards from {100 * (i + 1) + base}, one number per line, and do not stop.") for i in range(n)]
        out["short"] = summary(*together(server, short, args.max_tokens))
        out["footprint_mib"] = server.footprint_mib()
    finally:
        out_code = server.stop()
    out["exit"] = out_code
    return out


def calibrate(args):
    """How many rule lines make --system-tokens tokens, counted by llama-server's tokenizer."""
    server = Server("llama", "cpu", args)
    try:
        low, high = 1, 4
        while server.tokens_in(system_prompt(0, high)) < args.system_tokens:
            low, high = high, high * 2
        while low + 1 < high:
            mid = (low + high) // 2
            if server.tokens_in(system_prompt(0, mid)) < args.system_tokens:
                low = mid
            else:
                high = mid
        return high, server.tokens_in(system_prompt(0, high))
    finally:
        server.stop()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--vortex", default=os.path.join(os.path.dirname(__file__), "..", "target", "release", "vortex"))
    ap.add_argument("--vortex-gpu", default="metal", help="vortex's GPU backend: metal or vulkan")
    ap.add_argument("--backends", default="gpu,cpu")
    ap.add_argument("--engines", default="vortex,llama")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--system-tokens", type=int, default=4000)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--context", type=int, default=0, help="per request; default: system tokens + max tokens + 384")
    ap.add_argument("--vortex-arg", action="append", default=[], help="an extra argument for vortex serve (repeatable)")
    ap.add_argument("--llama-arg", action="append", default=[], help="an extra argument for llama-server (repeatable)")
    ap.add_argument("--logs", default=".", help="directory for the servers' logs")
    ap.add_argument("--out", help="write the results as JSON here")
    args = ap.parse_args()
    args.context = args.context or args.system_tokens + args.max_tokens + 384
    os.makedirs(args.logs, exist_ok=True)

    lines, tokens = calibrate(args)
    print(f"system prompt: {lines} rules, {tokens} tokens; per-request context {args.context}; "
          f"{args.parallel} at once; {args.max_tokens} tokens asked for", flush=True)
    runs = []
    for backend in args.backends.split(","):
        for repeat in range(args.repeats):
            for engine in args.engines.split(","):
                started = time.monotonic()
                result = run(engine, backend, args, lines, repeat)
                runs.append(result)
                s, sh, again, short = result["single"], result["shared"], result["shared-again"], result["short"]
                print(f"{engine:6} {backend:3} #{repeat}: single {s.get('prompt_per_s')} prompt tok/s, "
                      f"{s.get('decode_per_s')} decode tok/s | shared {sh['wall_s']} s, first token "
                      f"{sh['first_token_s']['median']} s (max {sh['first_token_s']['max']}), "
                      f"{sh['cached_tokens']} cached | again {again['wall_s']} s | short {short['wall_s']} s, "
                      f"{short['generated_per_s']} tok/s | footprint {result['footprint_mib']} MiB | exit "
                      f"{result['exit']} | {time.monotonic() - started:.0f} s", flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"args": vars(args), "system_prompt_rules": lines, "system_prompt_tokens": tokens,
                       "runs": runs}, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
