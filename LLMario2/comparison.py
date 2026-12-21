"""Run one-stream comparisons against two local engines on the same GGUF."""
import argparse
import json
import math
from pathlib import Path
import platform
from statistics import mean
import subprocess

import field60 as field
import personal as pc
import power_source

ENGINES = ("LLMario", "llama.cpp", "Ollama")


def order(i, prior=False):
    # Williams square balances each predecessor and each position.
    if prior:
        arms = ("P66", "llama.cpp", "LLMario", "Ollama")
        return tuple(arms[(j+i+2)%4] for j in (0,1,3,2))
    seq = ENGINES if (i//3)%2==0 else ENGINES[::-1]
    return seq[i%3:]+seq[:i%3]


def summarize(rows, workload, rounds, prior=False):
    if workload=="continuous":
        # Use the same strict scorer for both articles. The second clock
        # starts at completion of the first response on the same worker.
        cold,warm=[],[]
        for r in rows:
            a,b=r["replies"]
            if r["seconds"]!=b["elapsed"] or b["first"]<=a["elapsed"]:
                raise ValueError("Invalid sequential response times")
            cold.append(dict(r,seconds=a["elapsed"],replies=[a]))
            second=dict(b,elapsed=b["elapsed"]-a["elapsed"],first=b["first"]-a["elapsed"])
            warm.append(dict(r,seconds=second["elapsed"],replies=[second]))
        result=summarize(cold,"article",rounds,prior)
        follow=summarize(warm,"article",rounds,prior)
        for arm,entry in result.items():
            entry["warm"]=follow[arm]
            totals={r["round"]:r["seconds"] for r in rows if r["engine"]==arm}
            entry["session_s"]=mean(totals.values())
            if arm!="LLMario":
                if not entry["excluded_rounds"] and not follow[arm]["excluded_rounds"]:
                    entry["session_wins"]=sum(r["seconds"]<totals[r["round"]] for r in rows if r["engine"]=="LLMario")
                entry["session_consistent"]=bool(entry.get("consistent") and follow[arm].get("consistent")
                                                  and entry.get("session_wins")==rounds)
        return result
    engines=order(0,prior)
    n=len(engines)
    if rounds < n or rounds % n or len(rows) != rounds*n:
        raise ValueError("Expected complete balanced rotations")
    groups = {name: sorted((r for r in rows if r["engine"] == name),
                           key=lambda r: r["round"]) for name in engines}
    if any([r["round"] for r in group] != list(range(rounds)) for group in groups.values()):
        raise ValueError("Missing or duplicate engine round")

    def metrics(row):
        replies = row["replies"]
        article = workload == "article"
        expected = {"article": 1, "writing": 2, "chat": 2, "documents": 3}[workload]
        if len(replies) != expected or any(not t["sha256"] or t["tokens"] < 1 for t in replies):
            raise ValueError("Incomplete output")
        values = dict(total_s=row["seconds"])
        if workload=="writing":
            if any(t["elapsed"]<=t["first"] or t["tokens"]<96 for t in replies):
                raise ValueError("Incomplete writing sample")
            values.update(first_s=replies[0]["first"], warm_s=replies[1]["elapsed"]-replies[0]["elapsed"],
                          decode_s=sum(t["elapsed"]-t["first"] for t in replies))
        if article:
            t = replies[0]
            if not all(math.isfinite(t[k]) and t[k]>0 for k in ("second_half_chars_s","max_gap_ms")):
                raise ValueError("Missing delivery metrics")
            if t["tokens"] < 768 or t["elapsed"] != row["seconds"] or t["elapsed"] <= t["first"]:
                raise ValueError("Short or invalid article")
            if len(t["quarters_chars_s"])!=4 or not all(math.isfinite(v) and v>0 for v in t["quarters_chars_s"]):
                raise ValueError("Missing quarter rates")
            values.update(first_s=t["first"], decode_s=(t["elapsed"]-t["first"]),
                          tail_s_per_char=1/t["tail_chars_s"] if t["tail_chars_s"] else 0)
        if not all(math.isfinite(x) and x > 0 for x in values.values()):
            raise ValueError("Invalid timing")
        return values

    times = {a: [metrics(r) for r in group] for a, group in groups.items()}
    def signature(r):
        return [(t["sha256"], t["tokens"]) for t in r["replies"]]
    def correct(r):
        return workload in ("article","writing") or all(t["exact"] is True for t in r["replies"])
    result = {}
    for arm, group in groups.items():
        report = dict(mean_s=mean(r["seconds"] for r in group))
        if workload == "article":
            report["quarters_chars_s"]=[mean(r["replies"][0]["quarters_chars_s"][i] for r in group) for i in range(4)]
            report.update(second_half_chars_s=mean(r["replies"][0]["second_half_chars_s"] for r in group),
                          max_gap_ms=max(r["replies"][0]["max_gap_ms"] for r in group),
                          tps=sum(r["replies"][0]["tokens"]-1 for r in group) /
                          sum(t["decode_s"] for t in times[arm]),
                          first_s=mean(t["first_s"] for t in times[arm]),
                          tail_chars_s=mean(r["replies"][0]["tail_chars_s"] for r in group))
        elif workload == "writing":
            report.update(warm_s=mean(t["warm_s"] for t in times[arm]),
                          tps=sum(t["tokens"]-1 for r in group for t in r["replies"]) /
                              sum(t["decode_s"] for t in times[arm]))
        else:
            report["correct_sessions"] = sum(map(correct,group))
        if arm != "LLMario":
            invalid = [i for i,(a,b) in enumerate(zip(groups["LLMario"],group))
                       if not (correct(a) and correct(b) and signature(a)==signature(b))]
            report["excluded_rounds"] = invalid
            if not invalid:
                report["wins"] = {k:sum(a[k]<b[k] for a,b in zip(times["LLMario"],times[arm]))
                                  for k in times[arm][0]}
                report["consistent"] = all(n == rounds for n in report["wins"].values())
        result[arm] = report
    return result


def run(args):
    prior=getattr(args,"prior",False)
    n=len(order(0,prior))
    if args.rounds < n or args.rounds % n:
        raise ValueError("Choose a positive multiple of the engine count")
    args.record_synthetic = args.workload=="chat"
    args.sustained = args.workload == "writing"
    args.long_pair = args.workload=="continuous"
    args.single_stream = args.long_pair or args.workload == "article"
    args.independent = args.workload == "documents"
    if prior and (pc.LINUX or not (pc.BIN/"p66").is_file()):
        raise ValueError("Prior control requires the saved Mac worker")
    model, digest, extras = field.verify_model(args.model,args.store,args.tag)
    output = dict(prior=prior,workload=args.workload, context=field.CONTEXT, rounds=args.rounds,
                  system=platform.platform(), machine=platform.machine(), battery=power_source.read(),
                  model_sha256=digest, ollama_metadata=extras, sessions=[])
    if platform.system()=="Darwin":
        output["hardware"]=subprocess.check_output(["sysctl","-n","hw.model","machdep.cpu.brand_string"],text=True).splitlines()
    with args.output.open("x") as dest:
        for i in range(args.rounds):
            for arm in order(i,prior):
                if pc.plan(model,pc.available(),field.CONTEXT)["context"] != field.CONTEXT:
                    raise MemoryError("Insufficient capacity for comparable contexts")
                try:
                    # P60 is the legacy adapter name for the current desktop.session.
                    if arm=="P66":
                        from unittest.mock import patch
                        with patch.object(pc,"WORKER",pc.BIN/"p66"):
                            row=field.measure(args,"P60")
                    else:
                        row = field.measure(args,"P60" if arm=="LLMario" else arm)
                except ValueError as exc:
                    # Keep the remaining arms observable if an answer hits
                    # the generation budget. Never award an incomplete run.
                    if str(exc) not in ("Worker returned an incomplete test response.",
                                        "Incomplete llama.cpp reply","Incomplete Ollama reply",
                                        "Insufficient sustained output"):
                        raise
                    row=dict(error="incomplete response",replies=[])
                row.update(engine=arm,round=i)
                output["sessions"].append(row)
                print(i,arm,row["error"] if "error" in row else round(row["seconds"],3),flush=True)
                dest.seek(0)
                json.dump(output,dest,indent=2)
                dest.truncate()
                dest.flush()
        if any("error" in r for r in output["sessions"]):
            raise ValueError("Incomplete responses recorded. No timing comparison awarded.")
        output["summary"]=summarize(output["sessions"],args.workload,args.rounds,prior)
        dest.seek(0)
        json.dump(output,dest,indent=2)
        dest.truncate()
    print(output["summary"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("model","store","server","ollama","output"):
        parser.add_argument(name,type=lambda path:Path(path).resolve())
    parser.add_argument("tag")
    parser.add_argument("--prior",action="store_true",help="lab only, include the P66 worker in four-way rotations")
    parser.add_argument("--rounds",type=int,default=3)
    parser.add_argument("--workload",choices=("article","continuous","chat","documents","writing"),default="article")
    run(parser.parse_args())
