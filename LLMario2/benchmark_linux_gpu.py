"""Compare Linux LLMario2 portable with the same external worker on CPU and GPU."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import time

import benchmark_windows as bench
import devices
import direct
import portable

PACKAGES = {
    "cuda-12.8": "bacf304de36f0c606f18c9d68a211365c3c9f238f2ff157c1c8adaf57e27a330",
    "rocm-10.0": "91e10b34aaa024cfe1a0e442235aa36e347ebd9a94fdd7bd0700bd3d21073a86",
    "vulkan": "96e875d4870a1d0607132b4447a19ef01ea1551f51c25515e97ff4fbf6ad5b2f",
    "cpu": "881768c96a88784bfd9e90e68855612ab3929a03c2e58c80b5492fa396588529",
}


def download(path, url, digest):
    if not path.exists():
        subprocess.run(["curl", "-fsSL", "--retry", "2", "--max-time", "240",
                        "-o", str(path)+".part", url], check=True)
        Path(str(path)+".part").replace(path)
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError("Hash mismatch: " + path.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=PACKAGES)
    args = parser.parse_args()
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise SystemExit("Linux x86_64 required")
    base = Path("benchmark-data").resolve()
    root = base / args.backend
    root.mkdir(exist_ok=True, parents=True)
    variant = "" if args.backend == "cpu" else "-"+args.backend
    file = f"llama-b13132-bin-ubuntu{variant}-x64.tar.gz"
    download(root/file, "https://github.com/ggml-org/llama.cpp/releases/download/b13132/"+file,
             PACKAGES[args.backend])
    subprocess.run(["tar", "-xzf", file, "--no-same-owner"], cwd=root, check=True)
    worker = next(root.rglob("llama-server"))
    os.environ["LD_LIBRARY_PATH"] = str(worker.parent) + ":" + os.environ.get("LD_LIBRARY_PATH","")
    os.environ["LLMARIO_LOCAL_WORKER"] = str(worker)
    os.environ["LLAMA_ARG_LOG_VERBOSITY"] = "4"
    inventory = devices.inspect(worker, portable.capabilities(worker))
    cpu = next(s.split(":",1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
               if s.startswith("model name"))
    print(cpu, direct.threads(), inventory.summary(), flush=True)
    arms = {"llamacpp":"cpu"}
    if args.backend != "cpu":
        for d in inventory.devices:
            if d.family in ("cuda","vulkan","rocm","sycl") and not any(
                    x in d.name.lower() for x in ("llvmpipe","swiftshader","lavapipe")):
                arms[d.id] = d.id
        if len(arms) < 2:
            raise SystemExit("No physical GPU detected. Skipping comparison.")
    model = base / bench.MODEL
    download(model, *bench.ASSETS[bench.MODEL])
    report = dict(version=bench.VERSION, model=bench.MODEL, backend=args.backend,
                  cpu=cpu, context=bench.CONTEXT, inventory=inventory.summary(), runs={})
    state = root / str(time.time_ns())
    for index, order in enumerate((list(arms), list(reversed(arms)))):
        for arm in order:
            row = bench.launch(model, state/f"{arm}-{index}", "native", arms[arm], index)
            print(arm, row["layers"], [round(r["decode_tps"],2) for r in row["samples"]], flush=True)
            report["runs"].setdefault(arm, []).append(row)
            report["summary"] = bench.summarize(report["runs"])
            (root/"results.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report["summary"],indent=2))


if __name__ == "__main__":
    main()
