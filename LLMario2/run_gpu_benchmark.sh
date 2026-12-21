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
export BENCH_MODEL="${2:-0.8b}"
python3 -Bu - "$backend" <<'PY'
import os
import benchmark_linux_gpu as runner
if os.environ["BENCH_MODEL"]=="9b":
    runner.bench.MODEL="Qwen3.5-9B-Q4_K_M.gguf"
    runner.bench.ASSETS[runner.bench.MODEL]=(
        "https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/resolve/3885219b6810b007914f3a7950a8d1b469d598a5/"+runner.bench.MODEL,
        "03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8")
print("MODEL",runner.bench.MODEL)
runner.main()
PY
python3 - "$backend" <<'PY'
import sys,json
d=json.load(open("benchmark-data/"+sys.argv[1]+"/results.json"))
print("HOST",d["cpu"],d["model"],d["inventory"]["devices"])
for arm, launches in d["runs"].items():
    for run in launches:
        print("SAMPLES",arm,run["threads"],run["layers"],round(run["launch_s"],4),[[s["prompt"],round(s["first_ms"],3),round(s["total_ms"],3),round(s["decode_tps"],4)] for s in run["samples"]])
print("BENCHMARK_COMPLETE")
PY
