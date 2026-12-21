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
if (( $# == 0 )); then set -- 0.8b; fi
python3 -Bu - "$backend" "$@" <<'PY'
import json
from pathlib import Path
import subprocess
import sys
import traceback
import benchmark_linux_gpu as runner

models = {
    "9b": ("9B", "3885219b6810b007914f3a7950a8d1b469d598a5",
           "03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8"),
    "27b": ("27B", "3221f178a6b842d04f1fb42f1c413534adcc0a6a",
            "84b5f7f112156d63836a01a69dc3f11a6ba63b10a23b8ca7a7efaf52d5a2d806"),
    "35b": ("35B-A3B", "bc014a17be43adabd7066b7a86075ff935c6a4e2",
            "3b46d1066bc91cc2d613e3bc22ce691dd77e6f0d33c9060690d24ce6de494375"),
}
sizes = sys.argv[2:]
del sys.argv[2:]
default = runner.bench.MODEL
base = Path("benchmark-data").resolve()
base.mkdir(exist_ok=True)
reports = []
for size in sizes:
    runner.bench.MODEL = default
    if size != "0.8b":
        variant, rev, digest = models[size]
        runner.bench.MODEL = f"Qwen3.5-{variant}-Q4_K_M.gguf"
        url = f"https://huggingface.co/unsloth/Qwen3.5-{variant}-GGUF/resolve/{rev}/{runner.bench.MODEL}"
        runner.bench.ASSETS[runner.bench.MODEL] = (url, digest)
    model = base / runner.bench.MODEL
    print("MODEL", model.name)
    try:
        if size in ("27b", "35b"):
            # Allow a longer transfer. The runner verifies SHA-256 before loading.
            subprocess.run(["curl", "-fsSL", "--retry", "2", "--max-time", "540",
                            "-w", "downloaded %{size_download} bytes in %{time_total}s",
                            "-o", str(model), url], check=True)
            print()
        runner.main()
        result = base / sys.argv[1] / "results.json"
        reports.append(json.loads(result.read_text()))
        result.replace(result.with_name(f"results-{size}.json"))
    except (Exception, SystemExit):
        traceback.print_exc()
    finally:
        model.unlink(missing_ok=True)

for d in reports:
    print("HOST", d["cpu"], d["model"], d["inventory"]["devices"])
    for arm, launches in d["runs"].items():
        for run in launches:
            print("SAMPLES", arm, run["threads"], run["layers"], round(run["launch_s"], 4),
                  [[s["prompt"], round(s["first_ms"], 3), round(s["total_ms"], 3),
                    round(s["decode_tps"], 4)] for s in run["samples"]])
if len(reports) != len(sizes):
    raise SystemExit("Incomplete comparison")
print("BENCHMARK_COMPLETE")
PY
