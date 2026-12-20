"""Personal benchmark for a trusted GGUF and an isolated, pre-imported Ollama tag."""
import argparse
import io
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import platform
import re
import socket
import statistics
import subprocess
import tempfile
import time
from urllib.request import Request

import desktop
import direct
import personal as pc
import portable
import power_source

clock = time.perf_counter
CONTEXT = 4096
QUESTIONS = (("What is the capital of Japan? Only name the city.", "Tokyo"),
             ("What country is that city in? Only name the country.", "Japan"))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_model(path, store, name):
    if not re.fullmatch("[a-z0-9][a-z0-9_-]*", name):
        raise ValueError("Use a simple local tag name without :latest.")
    model = portable.metadata(path)
    if len(model["files"]) != 1:
        raise ValueError("This field comparison requires a single GGUF.")
    signature = digest(path)
    manifests = [store / folder / host / "library" / name / "latest"
                 for folder, host in (("manifests-v2", "ollama.com"),
                                      ("manifests", "registry.ollama.ai"))]
    found = [p for p in manifests if p.is_file()]
    if not found:
        raise ValueError("Missing local Ollama tag in the designated benchmark store.")
    extras = []
    for file in found:
        layers = json.loads(file.read_text())["layers"]
        if (not layers or layers[0]["mediaType"] != "application/vnd.ollama.image.model"
                or layers[0]["digest"] != "sha256:" + signature):
            raise ValueError("Use a matching, unmodified GGUF import as the first layer.")
        for layer in layers[1:]:
            kind = layer["mediaType"]
            hash_id = layer["digest"]
            if (kind not in ("application/vnd.ollama.image.template", "application/vnd.ollama.image.params")
                    or not re.fullmatch("sha256:[0-9a-f]{64}", hash_id)):
                raise ValueError("Unexpected Ollama layer")
            blob = store / "blobs" / hash_id.replace(":", "-")
            if digest(blob) != hash_id[7:]:
                raise ValueError("Ollama metadata digest mismatch")
            if kind.endswith(".params") and set(json.loads(blob.read_text())) != {"stop"}:
                raise ValueError("Only stop sequences are allowed as extra sampling parameters")
            extras.append(dict(kind=kind, digest=hash_id))
    if digest(store / "blobs" / ("sha256-" + signature)) != signature:
        raise ValueError("Ollama blob differs from selected file.")
    return model, signature, extras


@contextmanager
def engine(args, arm, work):
    slots=2 if getattr(args,"paired",False) and arm!="Serial" else 1
    if arm in ("P60","Serial"):
        params = desktop.arguments().parse_args([str(args.model), "--context", str(CONTEXT)])
        params.plain_chatml=getattr(args,"plain_chatml",False)
        params.batch = args.independent or getattr(args,"paired",False)
        params.paired = slots==2
        start = clock()
        with desktop.session(params, work) as (ep, _, plan, _, _):
            if ep.slots!=slots:
                raise ValueError("Two slots unavailable on the selected route")
            if plan["context"] != CONTEXT:
                raise ValueError("Context reduced during admission")
            ep.field_policy = plan.get("workload_policy","default")
            ep.field_settings = {k:plan.get(k) for k in ("profile","route","loading","execution","metal_chunk","mv_layout","short_tail","joined_prefill","shared_logits_capable","growing_capable","lanes_capable","plain_chatml","qualified_decode","decode_threads","prompt_threads")}
            ep.field_settings["worker"]=ep.worker.name
            yield start, ep
        return
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = str(sock.getsockname()[1])
    address = "127.0.0.1:" + port
    env = pc.environment(work)
    env.update(USERPROFILE=str(work), TEMP=str(work), TMP=str(work))
    if arm == "Ollama":
        cmd = [str(args.ollama), "serve"]
        env.update(OLLAMA_HOST=address, OLLAMA_MODELS=str(args.store), OLLAMA_NO_CLOUD="1",
                   OLLAMA_CONTEXT_LENGTH=str(CONTEXT), OLLAMA_NUM_PARALLEL=str(slots))
        health = "/api/tags"
    else:
        cmd = [str(args.server), "--model", str(args.model), "--host", "127.0.0.1",
               "--port", port, "--ctx-size", str(CONTEXT*slots), "--parallel", str(slots),
               "--jinja", "--no-webui", "--alias", "local"]
        if pc.LINUX and slots==2:
            cmd.extend(["--threads",str(direct.threads()),"--threads-batch",str(direct.threads())])
        health = "/health"
    url = "http://" + address
    with (work / "server.log").open("w") as log:
        start = clock()
        child = subprocess.Popen(cmd, env=env, stdout=log, stderr=log)
        try:
            while child.poll() is None and clock() - start < 180:
                try:
                    with desktop.local.open(url + health, timeout=2):
                        break
                except OSError:
                    time.sleep(.02)
            else:
                raise RuntimeError(arm + " did not become ready")
            yield start, url
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(30)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()


def external(url, arm, name, messages, emit, *, paired=False, limit=512):
    ollama = arm == "Ollama"
    if ollama:
        route = "/api/chat"
        body = dict(model=name, messages=messages, stream=True, think=False,
                    options=dict(temperature=0, num_ctx=CONTEXT, num_predict=limit))
    else:
        route = "/v1/chat/completions"
        body = dict(model="local", messages=messages, stream=True, temperature=0,
                    max_tokens=limit, chat_template_kwargs={"enable_thinking":False},
                    stream_options={"include_usage":True})
    if paired and pc.LINUX and ollama:body["options"]["num_thread"]=direct.threads()
    req = Request(url + route, json.dumps(body).encode(), {"Content-Type":"application/json"})
    done = False
    finish = tokens = None
    with desktop.local.open(req, timeout=240) as stream:
        for line in stream:
            if not ollama:
                if not line.startswith(b"data:"):
                    continue
                line = line[5:].strip()
                if line == b"[DONE]":
                    done = True
                    break
            data = json.loads(line)
            if "error" in data:
                raise ValueError(data["error"])
            if ollama:
                emit(data.get("message", {}).get("content", ""))
                if data.get("done"):
                    done, finish, tokens = True, data["done_reason"], data["eval_count"]
            else:
                for choice in data["choices"]:
                    emit(choice["delta"].get("content") or "")
                    finish = choice.get("finish_reason") or finish
                if data.get("usage"):
                    tokens = data["usage"]["completion_tokens"]
    if not done or finish != "stop":
        raise ValueError("Incomplete " + arm + " reply")
    return tokens


class Usage:
    path = True
    def __init__(self, original):
        self.original = original
        self.tokens = None

    def observe(self, *values):
        self.cached = values[1]
        self.tokens = values[2]
        if self.original:
            self.original.observe(*values)


def document_questions():
    records = "".join(f"Order {100+i} ships to gate {3500+i}.\n" for i in range(48))
    return [(records + f"Which gate is assigned to order {100+i}? Return digits only.", str(3500+i))
            for i in (43, 6, 21)]


ARTICLE=("Write an 800-word practical article for a community newsletter about organizing a neighborhood repair day. "
        "Cover planning, volunteer roles, welcoming beginners, a realistic timeline, and follow-up. "
        "Use a title and eight detailed sections with concrete examples. Write only the article.")

SUSTAINED = (
    "Write a practical guide of about 140 words on preparing a bicycle for a weekend trip. Include an explanation of how to check tire pressure and brakes.",
    "Write a 140-word story about a librarian who finds an old map. Use dialogue and give the story a clear ending.",
)


def jobs_for(args):
    if getattr(args,"long_pair",False):
        return [(ARTICLE,None),("Write a detailed 700-word guide to planning and maintaining a community garden. "
                                "Cover site selection, budgets, seasonal work and volunteer coordination.",None)]
    if getattr(args,"single_stream",False):return [(ARTICLE,None)]
    if getattr(args, "sustained", False):
        return [(prompt,None) for prompt in SUSTAINED]
    if getattr(args, "generation", False):
        return [("Why does a cold glass get wet on the outside? Explain it to a child in two sentences.", None)]
    return document_questions() if args.independent else QUESTIONS


def measure(args, arm):
    with tempfile.TemporaryDirectory(dir=pc.ROOT/"tmp") as folder, engine(args, arm, Path(folder)) as (start, ep):
        ready = clock()-start
        history, replies = [], []
        if arm == "P60":
            ep.meter = Usage(ep.meter)
        jobs = jobs_for(args)
        single=getattr(args,"single_stream",False)
        limit=2048 if single else 512
        for prompt, expected in jobs:
            if args.independent or getattr(args,"sustained",False) or getattr(args,"long_pair",False):
                history = []
            first = None
            chunks = []
            if single:
                from decode_policy import Delivery
                delivery=Delivery()
            def emit(text):
                nonlocal first
                if single:delivery(text)
                if first is None and text.strip():
                    first = clock() - start
                chunks.append(text)
            if arm == "P60":
                ep.meter.tokens = None
                if args.independent:
                    output = io.StringIO()
                    desktop.independent(ep, [prompt], False, output, guard=True)
                    answer = json.loads(output.getvalue())["answer"]
                    history = [dict(content=answer)]
                    emit(answer)
                else:
                    history = desktop.reply(ep, history, prompt, emit=emit, guard=True,guard_limit=limit)
                tokens = ep.meter.tokens
            else:
                history.append(dict(role="user", content=prompt))
                tokens = external(ep, arm, args.tag, history, emit,limit=limit)
                history.append(dict(role="assistant", content="".join(chunks)))
            elapsed = clock() - start
            answer = history[-1]["content"]
            if not first or not tokens or answer != "".join(chunks):
                raise ValueError("Missing text or token accounting")
            replies.append(dict(cached=ep.meter.cached if arm=="P60" else None, first=None if args.independent else first, elapsed=elapsed, tokens=tokens, exact=None if expected is None else answer.strip()==expected,
                                sha256=hashlib.sha256(answer.encode()).hexdigest()))
            if getattr(args,"record_synthetic",False) and expected is not None:
                replies[-1]["synthetic_text"]=answer
            if single:
                if tokens<768 or not delivery.tail_rate():raise ValueError("Insufficient sustained output")
                replies[-1]["tail_chars_s"]=delivery.tail_rate()
                points=delivery.points
                if len(points)>2:
                    cuts=[points[0]]+[next(p for p in points if 4*p[0]>=q*delivery.length) for q in (1,2,3,4)]
                    replies[-1]["quarters_chars_s"]=[(b-a)/(end-start) if end>start else 0
                                                     for (a,start),(b,end) in zip(cuts,cuts[1:])]
                    half=next((n,t) for n,t in points if 2*n>=delivery.length)
                    replies[-1]["second_half_chars_s"]=(delivery.length-half[0])/(points[-1][1]-half[1]) if points[-1][1]>half[1] else 0
                    replies[-1]["max_gap_ms"]=1000*max(b[1]-a[1] for a,b in zip(points,points[1:]))
        return dict(engine=arm, seconds=elapsed, ready_s=ready, settings=getattr(ep,"field_settings",{}), replies=replies, policy=ep.field_policy if arm=="P60" else None)


def paired_wins(rows, arm, generation):
    """Pairs use the same round, regardless of the rotated position."""
    def measurements(engine):
        group=sorted((r for r in rows if r["engine"]==engine),key=lambda r:r["round"])
        if [r["round"] for r in group]!=[0,1,2]:
            raise ValueError("Missing or duplicate round")
        for r in group:
            metrics=dict(total=r["seconds"])
            if generation:
                replies=r["replies"]
                metrics["first"]=replies[0]["first"]
                metrics["decode"]=sum(t["elapsed"]-t["first"] for t in replies)
            yield metrics
    pairs=list(zip(measurements("P60"),measurements(arm),strict=True))
    return {k:sum(a[k]<b[k] for a,b in pairs) for k in pairs[0][0]}


PAIR_ARMS=("P60","llama.cpp","Serial","Ollama")


def queued_session(args,arm):
    """One model launch. Each prompt has its own history, parser and accounting."""
    with tempfile.TemporaryDirectory(dir=pc.ROOT/"tmp") as work, engine(args,arm,Path(work)) as (start,ep):
        def job(prompt,cancel):
            chunks=[]
            first=None
            def emit(chunk):
                nonlocal first
                if first is None and chunk.strip():first=clock()-start
                chunks.append(chunk)
            if arm in ("P60","Serial"):
                client=desktop.Endpoint(*ep,Usage(None))
                # Share only connection details and immutable request configuration.
                for key in ("controls","thinking","bundled","context","can_count"):
                    setattr(client,key,getattr(ep,key))
                desktop.reply(client,[],prompt,emit=emit,cancel=cancel,guard=True)
                tokens=client.meter.tokens
            else:
                tokens=external(ep,arm,args.tag,[dict(role="user",content=prompt)],emit,paired=True)
            if not first or not tokens or tokens<96:raise ValueError("Missing or short writing reply")
            return dict(tokens=tokens,first=first,elapsed=clock()-start,
                        sha256=hashlib.sha256("".join(chunks).encode()).hexdigest())
        if arm=="Serial":
            replies=[job(p,None) for p in SUSTAINED]
        else:
            replies=[r for _,r in desktop.ordered_pairs(SUSTAINED,job)]
        return dict(engine=arm,seconds=clock()-start,replies=replies)


def queue_summary(rows):
    def group(arm):
        data=sorted((r for r in rows if r["engine"]==arm),key=lambda r:r["round"])
        if [r["round"] for r in data]!=list(range(4)):raise ValueError("Missing or duplicate pair")
        return data
    if len(rows)!=16:raise ValueError("Incomplete paired test")
    def signature(data):
        return [[(t["sha256"],t["tokens"]) for t in r["replies"]] for r in data]
    base=group("P60")
    reference=signature(group("Serial"))
    result={}
    for arm in PAIR_ARMS:
        data=group(arm)
        if any("error" in r for r in data):
            result[arm]=dict(matched=False,mean_s=None,first_complete_s=None,wins=None,median_pct=None,
                             error=next(r["error"] for r in data if "error" in r))
            continue
        valid=signature(base)==reference==signature(data) and all(len(pair)==2 for pair in reference)
        savings=[100*(1-a["seconds"]/b["seconds"]) for a,b in zip(base,data)] if valid and arm!="P60" else []
        result[arm]=dict(matched=valid,mean_s=statistics.mean(r["seconds"] for r in data),
                         first_complete_s=statistics.mean(r["replies"][0]["elapsed"] for r in data),
                         wins=sum(x>0 for x in savings) if savings else None,
                         median_pct=statistics.median(savings) if savings else None)
    return result


def queue_test(args,model,signature,extras):
    rows=[]
    for i in range(4):
        arms=PAIR_ARMS[2:]+PAIR_ARMS[:2] if i>=2 else PAIR_ARMS
        for arm in (arms if i%2==0 else arms[::-1]):
            if direct.pair_estimate(model,CONTEXT)>pc.available()*4//5:
                raise MemoryError("Insufficient memory for two full contexts")
            print(i,arm,flush=True)
            try:
                rows.append(dict(round=i,**queued_session(args,arm)))
            except ValueError as exc:
                # Keep all attempts visible. An incomplete control should
                # invalidate only comparisons that depend on that control.
                rows.append(dict(round=i,engine=arm,replies=[],error=str(exc)[:160]))
    result=dict(workload="paired",model_sha256=signature,ollama_metadata=extras,context=CONTEXT,
                system=platform.system(),cpu=platform.machine(),sessions=rows,summary=queue_summary(rows))
    with args.output.open("x") as f:json.dump(result,f,indent=2)
    print(result["summary"])


def run(args):
    model, signature, extras = verify_model(args.model, args.store, args.tag)
    if args.output.exists():
        raise FileExistsError(args.output)
    if getattr(args,"paired",False):return queue_test(args,model,signature,extras)
    engines = ["P60", "llama.cpp", "Ollama"]
    rows = []
    for index in range(3):
        for arm in engines[index:] + engines[:index]:
            if pc.plan(model, pc.available(), CONTEXT)["context"] != CONTEXT:
                raise MemoryError("Insufficient capacity for comparable contexts")
            print(index, arm, flush=True)
            rows.append(dict(round=index, **measure(args, arm)))
    def key(arm):
        return [(r["round"], t["sha256"], t["tokens"]) for r in rows if r["engine"]==arm
                for t in r["replies"] if t["exact"] is not False and (t["exact"] or t["tokens"]>1)]
    means = {arm:statistics.mean(r["seconds"] for r in rows if r["engine"]==arm) for arm in engines}
    required = 3 * len(jobs_for(args))
    savings = {arm:100*(1-means["P60"]/means[arm]) if len(key("P60"))==required and key("P60")==key(arm)
               else None for arm in engines[1:]}
    sustained = getattr(args, "sustained", False)
    single=getattr(args,"single_stream",False)
    generation = getattr(args, "generation", False) or sustained or single
    result = dict(workload="single-stream" if single else "sustained" if sustained else "generation" if generation else "independent" if args.independent else "chat", system=platform.system(), cpu=platform.machine(), battery=power_source.read(),
                  model_sha256=signature, ollama_metadata=extras, context=CONTEXT, sessions=rows, mean_s=means, savings_pct=savings)
    if generation:
        rates = {}
        for engine_name in engines:
            replies = [t for r in rows if r["engine"] == engine_name for t in r["replies"]]
            rates[engine_name] = dict(first_s=statistics.mean(r["replies"][0]["first"] for r in rows if r["engine"]==engine_name),
                tokens_per_s=sum(t["tokens"]-1 for t in replies)/sum(t["elapsed"]-t["first"] for t in replies))
            if single:
                rates[engine_name]["tail_chars_s"]=statistics.mean(t["tail_chars_s"] for t in replies)
        result["generation"] = rates
    result["wins"]={arm:paired_wins(rows,arm,generation) if savings[arm] is not None else None
                    for arm in engines[1:]}
    with args.output.open("x") as f:
        json.dump(result, f, indent=2)
    print(means, savings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "store", "server", "ollama", "output"):
        parser.add_argument(name, type=lambda path:Path(path).resolve())
    parser.add_argument("tag")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--paired",action="store_true",help="compare two concurrent writing jobs with both engines and serial P60")
    mode.add_argument("--single-stream",action="store_true",help="one long article, one active request, final-quarter delivery rate")
    mode.add_argument("--sustained", action="store_true", help="two longer streamed writing tasks on one worker")
    mode.add_argument("--generation", action="store_true", help="stream one explanation and measure generation after first text")
    mode.add_argument("--independent", action="store_true", help="three independent questions sharing the same 48-row document")
    run(parser.parse_args())
