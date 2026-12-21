"""Benchmark the LLMario2 2.3 Windows workers with matched, uncached prompts."""
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
from statistics import median
import subprocess
import tempfile
import time
import zipfile

import desktop
import devices
import personal as pc
from release_version import APP_NAME, PACKAGE, VERSION

ARCHIVE = PACKAGE + "-Windows-x64-Native.zip"
MODEL = "Qwen3.5-0.8B-Q4_0.gguf"
ASSETS = {
    ARCHIVE: ("https://github.com/mannysinghx/LLMario/releases/download/llmario2-v2.3.0-beta.1/" + ARCHIVE,
              "d6f66155759674174943cb4537148e40318ab94c0d2e62c4f75fe1d56671468e"),
    MODEL: ("https://huggingface.co/ggml-org/Qwen3.5-0.8B-GGUF/resolve/8fea620810c4afa23dd6443f999a48574c1611a3/" + MODEL,
            "57d1997790d1744fba5b40a7317df71ea5e2acee28c47e78f0cce39c0703f8cf"),
}
PROMPTS = [f"Write a detailed 600 word guide to {topic}. Explain each step and give examples."
           for topic in ("growing tomatoes", "building a bookshelf", "making bread")]
LIMIT = 128
CONTEXT = 4096


def fetch(root, name):
    url, expected = ASSETS[name]
    path = root / name
    print("Downloading and verifying", name, flush=True)
    subprocess.run(["curl.exe", "-fLsS", "--retry", "3", "--max-time", "600", "-o", str(path), url], check=True)
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError("Download checksum mismatch for " + name)
    return path


class Usage:
    path = True

    def observe(self, prompt, cached, tokens, first, elapsed, finish):
        if cached or tokens != LIMIT or finish != "length" or not first or elapsed <= first:
            raise ValueError(f"Invalid sample: {cached=} {tokens=} {finish=} {first=} {elapsed=}")
        self.row = dict(prompt_tokens=prompt, cached=cached, tokens=tokens, first_ms=first*1000,
                        total_ms=elapsed*1000, decode_tps=(tokens-1)/(elapsed-first))


def measure(endpoint, prompt):
    usage = Usage()
    original = endpoint.meter
    endpoint.meter = usage
    try:
        answer = desktop.reply(endpoint, [], prompt, emit=lambda _: None, limit=LIMIT)[-1]["content"]
    finally:
        endpoint.meter = original
    return dict(usage.row, answer_sha256=hashlib.sha256(answer.encode()).hexdigest())


def launch(model, root, engine, device, index):
    args = desktop.arguments().parse_args([str(model), "--context", str(CONTEXT), "--power", "auto",
                                          "--kv", "default", "--backend", engine, "--device", device])
    start = time.perf_counter()
    with desktop.session(args, root) as (endpoint, _, plan, _, _):
        load = time.perf_counter()-start
        if plan["route"] != device or plan["fallback"] or plan["context"] != CONTEXT:
            raise ValueError("Placement or context changed, rejected " + device)
        if platform.system()=="Linux":
            log = next(root.rglob("startup.log")).read_text(errors="replace")
            plan["gpu_layers"] = devices.offloaded_layers(log)
            if device == "cpu" and plan["gpu_layers"]:
                raise ValueError("CPU baseline offloaded layers")
        elif device != "cpu" and plan.get("backend") != "vulkan":
            raise ValueError("Expected Vulkan")
        if device != "cpu" and not plan.get("gpu_layers"):
            raise ValueError("No verified GPU offload")
        endpoint.uncached = True
        check = desktop.reply(endpoint, [], "What is 2 + 3? Reply with the digit only.", emit=lambda _: None, limit=32)
        if check[-1]["content"].strip() != "5":
            raise ValueError("Warmup arithmetic check failed")
        rows = [dict(prompt=i, **measure(endpoint, PROMPTS[i])) for i in
                (range(len(PROMPTS)) if not index else reversed(range(len(PROMPTS))))]
        return dict(engine=plan["engine"], device=device, name=plan.get("device_name"),
                    layers=plan.get("gpu_layers", 0), threads=plan["decode_threads"],
                    launch_s=load, samples=rows)


def summarize(runs):
    summary = {}
    for arm, launches in runs.items():
        if len(launches) != 2:
            continue
        rows = [r for run in launches for r in run["samples"]]
        summary[arm] = dict(samples=len(rows), launch_s=median(r["launch_s"] for r in launches),
                            **{k: median(r[k] for r in rows) for k in ("first_ms","total_ms","decode_tps")})
    for arm, result in summary.items():
        if arm not in ("native","llamacpp"):
            for cpu in ("native","llamacpp"):
                if cpu in summary:
                    result["decode_vs_"+cpu] = result["decode_tps"]/summary[cpu]["decode_tps"]
                    result["latency_speedup_vs_"+cpu] = summary[cpu]["total_ms"]/result["total_ms"]
    return summary


def main():
    if platform.system() != "Windows" or VERSION != "2.3.0-beta.1":
        raise SystemExit("Requires Windows x64 and LLMario2 2.3.0-beta.1 source")
    for key in ("LLMARIO_LOCAL_WORKER", "LLMARIO_CPU_WORKER"):
        os.environ.pop(key, None)
    with tempfile.TemporaryDirectory(prefix="llmario-bench-") as temp:
        root = Path(temp)
        prefix = APP_NAME + "/_internal/runtimes/windows-amd64/"
        with zipfile.ZipFile(fetch(root, ARCHIVE)) as archive:
            for item in archive.namelist():
                if item.startswith(prefix) and not item.endswith("/"):
                    target = root/"windows-amd64"/item[len(prefix):]
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with archive.open(item) as src, target.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
        pc.WORKER = root/"windows-amd64/runtime.exe"
        pc.STOCK = pc.WORKER.parent/"upstream/llama-server.exe"
        model = fetch(root, MODEL)
        hardware = subprocess.check_output(["powershell.exe","-NoProfile","-Command",
            "@{cpu=(Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name);"
            "display=@(Get-CimInstance Win32_VideoController | Select-Object Name,DriverVersion)} | ConvertTo-Json -Compress"])
        inv = devices.windows_inventory(pc.WORKER.parent, "auto")
        report = dict(version=VERSION, model=MODEL, context=CONTEXT, hardware=json.loads(hardware),
                      os=platform.platform(), logical_cpus=os.cpu_count(), inventory=inv.summary(),
                      prompts=PROMPTS, runs={}, errors={})
        arms = {"native":("native","cpu"), "llamacpp":("llamacpp","cpu")}
        for card in inv.devices:
            if re.search("NVIDIA|GeForce|AMD|Radeon|Intel", card.name, re.I):
                arms[card.id] = ("llamacpp", card.id)
        print(report["hardware"], report["inventory"], flush=True)
        for index, order in enumerate((list(arms), list(reversed(arms)))):
            for arm in order:
                if arm in report["errors"]:
                    continue
                print(f"Pass {index+1}/2, testing {arm}", flush=True)
                try:
                    row = launch(model, root/f"state-{arm}-{index}", *arms[arm], index)
                    report["runs"].setdefault(arm, []).append(row)
                except Exception as exc:
                    report["errors"][arm] = str(exc).replace(str(root), "<temp>")[:500]
                    print(arm,report["errors"][arm],flush=True)
                report["summary"] = summarize(report["runs"])
                Path("windows-benchmark.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
        print(json.dumps(report["summary"],indent=2))
        if report["errors"]:
            raise SystemExit("Some devices failed. See windows-benchmark.json.")


if __name__ == "__main__":
    main()
