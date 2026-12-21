#!/usr/bin/env bash
# Run in a disposable x86_64 Ubuntu 24.04 GPU container with Python 3.11+.
set -euo pipefail
work=$(mktemp -d)
cd "$work"
rev=626077a7e2ca495c1389c416a9bd83557ec276f5
echo "LLMario2 GPU benchmark $rev"
curl -fsSL --retry 2 --max-time 90 "https://codeload.github.com/mannysinghx/LLMario/tar.gz/$rev" | tar -xz --strip-components=2 "LLMario-$rev/LLMario2"
python3 --version
case "$1" in
  nvidia)
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
    backend=cuda-12.8
    if ! python3 -c 'import ctypes; ctypes.CDLL("libcublas.so.12"); ctypes.CDLL("libcudart.so.12")' 2>/dev/null; then
        echo "Installing matching local CUDA libraries"
        curl -fsSL --max-time 180 --retry 2 https://github.com/ggml-org/llama.cpp/releases/download/b13132/cudart-llama-b13132-bin-ubuntu-cuda-12.8-x64.tar.gz -o cuda.tar.gz
        echo "1bc9525a3df676369a8ab0dfd1e5978002f27b2da272af70e2fc0259f19f90cc  cuda.tar.gz" | sha256sum -c -
        mkdir cuda
        tar -xzf cuda.tar.gz -C cuda
        export LD_LIBRARY_PATH="$(find "$work/cuda" -name '*.so*' -printf '%h\n' | sort -u | paste -sd:):${LD_LIBRARY_PATH:-}"
    fi
    ;;
  amd)
    backend=rocm-10.0
    ;;
  cpu) backend=cpu ;;
  *) exit 2 ;;
esac
shift
python3 -Bu - "$backend" "$@" <<'PY'
import concurrent.futures as futures
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import urllib.request

import benchmark_linux_gpu as runner
import desktop
import devices
import portable

pins = {
  "qwen4": [
    "unsloth/Qwen4-35B-A3B-GGUF",
    "3260a77d6f04ad2a5b227b1915b6a1d148140fad",
    [
      [
        "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
        23664328800,
        "d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433"
      ],
      [
        "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf",
        11520258240,
        "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"
      ]
    ]
  ],
  "glm": [
    "unsloth/GLM-4.5-Air-GGUF",
    "506d64aa8c5cfe9dbbf00bc7a15739438f83204d",
    [
      [
        "Q4_K_M/GLM-4.5-Air-Q4_K_M-00001-of-00002.gguf",
        50000746752,
        "3e7e5d25a6db33b7c90f8c5203d6f490d6c0a4f04a46f228af0e33727db5df5e"
      ],
      [
        "Q4_K_M/GLM-4.5-Air-Q4_K_M-00002-of-00002.gguf",
        22975001632,
        "ac6e50523d45c53faf3bf72d8fe109f3dd54bc6abe98a7773a3636112ead82a6"
      ]
    ]
  ],
  "r1": [
    "unsloth/DeepSeek-R1-Distill-Llama-70B-GGUF",
    "732dd974083ea5877d7b6d788b36fe7c2e5eab36",
    [
      [
        "DeepSeek-R1-Distill-Llama-70B-Q4_K_M.gguf",
        42520396448,
        "952ff479c48ac3ece81fb6d9a5a03bfeac215e6caac780fbe91ff8cb0e05bcf3"
      ]
    ]
  ],
  "k2": [
    "unsloth/Kimi-K2-Instruct-GGUF",
    "23bf90d8196ddfcb3328a6f60c99a9bdb5c1dadf",
    [
      [
        "UD-TQ1_0/Kimi-K2-Instruct-UD-TQ1_0-00001-of-00005.gguf",
        49582905408,
        "be45cc189a0de51d355ccd92d405fb50633edaad29e9b79bca5d3a5c2a90571e"
      ],
      [
        "UD-TQ1_0/Kimi-K2-Instruct-UD-TQ1_0-00002-of-00005.gguf",
        48952074080,
        "b192e7e848c7e23481f4e22b7ae8b65b4313bde1b1a1a7d8694ed39bd2a98291"
      ],
      [
        "UD-TQ1_0/Kimi-K2-Instruct-UD-TQ1_0-00003-of-00005.gguf",
        48910720864,
        "77464c1e0afa70c93708fbfff0c77bf3ecf5441942857289d0f263103836d1ac"
      ],
      [
        "UD-TQ1_0/Kimi-K2-Instruct-UD-TQ1_0-00004-of-00005.gguf",
        49998602048,
        "cc5302eca579f86beac04d706073d179222993e5a39a3c24a7ef3c8816dd9b48"
      ],
      [
        "UD-TQ1_0/Kimi-K2-Instruct-UD-TQ1_0-00005-of-00005.gguf",
        46159981824,
        "1acbadab33dffad40b1d2847c26ee9c689879b789a6a901eefb699afbe04c9fb"
      ]
    ]
  ],
  "linear": [
    "bartowski/moonshotai_Kimi-Linear-48B-A3B-Instruct-GGUF",
    "228dbe476e5a02091624a19068f4c962caa8a1c5",
    [
      [
        "moonshotai_Kimi-Linear-48B-A3B-Instruct-Q4_K_M.gguf",
        30061058720,
        "a1a7d865370652221f937163f7e94c99e1f114861335ba4f8666606843f1620f"
      ]
    ]
  ]
}


def fetch(job):
    url, path, start, stop = job
    with path.open("r+b") as dest:
        for attempt in range(3):
            dest.seek(start)
            result = subprocess.run(["curl", "-fsSL", "--max-time", "180",
                                     "--max-filesize", str(stop-start),
                                     "-r", f"{start}-{stop-1}", f"{url}?part={start}"],
                                    stdout=dest)
            if not result.returncode and os.lseek(dest.fileno(), 0, os.SEEK_CUR) == stop:
                return stop-start
            time.sleep(2**attempt)
    raise RuntimeError(f"Range failed {path} {start}")


def verify(item):
    path, expected = item
    with path.open("rb") as fp:
        if hashlib.file_digest(fp, "sha256").hexdigest() != expected:
            raise ValueError(f"Digest mismatch {path}")


def weights(name):
    repo, rev, files = pins[name]
    jobs, checks = [], []
    chunk = 512 << 20
    for file, length, digest in files:
        path = Path(file).name
        target = Path(path).resolve()
        with target.open("wb") as fp:
            fp.truncate(length)
        checks.append((target, digest))
        url = f"https://huggingface.co/{repo}/resolve/{rev}/{file}"
        jobs.extend((url, target, start, min(start+chunk, length))
                    for start in range(0, length, chunk))
    start = time.monotonic()
    total = 0
    print("FETCH", name, len(jobs))
    with futures.ThreadPoolExecutor(12) as pool:
        for i, task in enumerate(futures.as_completed([pool.submit(fetch,j) for j in jobs]), 1):
            total += task.result()
            if i % 32 == 0 or i == len(jobs):
                print(name, i, len(jobs), round(total/1e6/(time.monotonic()-start)), "MB/s")
        list(pool.map(verify, checks))
    print("VERIFIED", name, total)
    return checks[0][0]


def measure(endpoint, prompt, limit):
    url, key = endpoint
    body = dict(model="local", messages=[dict(role="user", content=prompt)],
                temperature=0, cache_prompt=False, max_tokens=limit, stream=False)
    req = urllib.request.Request(url+"/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type":"application/json","Authorization":"Bearer "+key})
    start = time.monotonic()
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req,timeout=480) as response:
        result = json.load(response)
    elapsed = time.monotonic()-start
    t = result["timings"]
    if (result["usage"]["completion_tokens"] != limit or t["predicted_n"] != limit
            or t.get("cache_n",0) or result["choices"][0]["finish_reason"] != "length"):
        raise ValueError(str(t))
    return [round(t["predicted_ms"],3), round(elapsed*1000,3), t["prompt_n"]]


def run(name, model, device):
    root = Path.cwd()/f"{name}-{device}-{time.time_ns()}"
    args = desktop.arguments().parse_args([str(model),"--context","4096","--power","auto",
                                           "--backend","native","--device",device])
    start = time.monotonic()
    print("START", name, device)
    try:
        with desktop.session(args,root) as (endpoint, _, plan, _, _):
            launch = round(time.monotonic()-start,3)
            log = next(root.rglob("startup.log")).read_text(errors="replace")
            layers = devices.offloaded_layers(log)
            if (plan["fallback"] or plan["context"] != 4096 or
                    (device=="cpu") != (plan["route"]=="cpu") or (layers>0) != (device!="cpu")):
                raise ValueError(f"Placement rejected {plan['route']} {layers}")
            print("READY", name, plan["route"], layers, launch)
            if device!="cpu":
                subprocess.run(["nvidia-smi","--query-gpu=index,memory.used","--format=csv"])
            measure(endpoint, "Write a long story about trees.", 8)
            samples = [measure(endpoint,p,128) for p in runner.bench.PROMPTS]
            return [name,device,plan["decode_threads"],layers,launch,samples]
    except Exception:
        for log in root.rglob("startup.log"):
            print(log.read_text(errors="replace")[-450:])
        raise


backend = sys.argv[1]
file = f"llama-b13132-bin-ubuntu-{backend}-x64.tar.gz"
runner.download(Path(file), "https://github.com/ggml-org/llama.cpp/releases/download/b13132/"+file,
                runner.PACKAGES[backend])
subprocess.run(["tar","-xzf",file,"--no-same-owner"],check=True)
worker = next(Path.cwd().rglob("llama-server"))
os.environ["LD_LIBRARY_PATH"] = str(worker.parent)+":"+os.environ.get("LD_LIBRARY_PATH","")
os.environ["LLMARIO_LOCAL_WORKER"] = str(worker)
os.environ["LLAMA_ARG_LOG_VERBOSITY"] = "4"
print(next(l for l in Path("/proc/cpuinfo").read_text().splitlines() if l.startswith("model name")))
print(devices.inspect(worker,portable.capabilities(worker)).summary())
rows = []
for name in sys.argv[2:]:
    try:
        model = weights(name)
        print("ARCH",portable.metadata(model)["architecture"])
        for device in ("auto","cpu"):
            try:
                rows.append(run(name,model,device))
                print("DATA",json.dumps(rows[-1],separators=(",",":")))
            except Exception:
                traceback.print_exc()
    except Exception:
        traceback.print_exc()
    finally:
        for filename, _, _ in pins[name][2]:
            Path(Path(filename).name).unlink(missing_ok=True)
for row in rows:
    print("FINAL",json.dumps(row,separators=(",",":")))
if len(rows)!=2*len(sys.argv[2:]):
    raise SystemExit("Incomplete benchmark")
PY
