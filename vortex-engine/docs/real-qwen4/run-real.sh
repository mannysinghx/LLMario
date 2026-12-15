#!/bin/zsh
# Runs crates/engine-backend/tests/real_logits.rs on the real Qwen4, on Metal, under the swap
# guard, with scripts/memory-sample.py beside it. Needs the owner's word and Docker stopped
# (see README.md). It builds the test for the current tree first (cargo test --no-run) and runs
# that binary, so the guard watches the test itself, not cargo.
# usage: docs/real-qwen4/run-real.sh <out-dir> <tag> <ids-file> <follow-file> <chunk> <profile 0|1>
# Writes <out-dir>/out-<tag>.txt (the test's output), guard-<tag>.log and mem-<tag>.jsonl.
# VORTEX_QWEN4_MODEL overrides the model; VORTEX_REAL_BACKEND=cpu runs the CPU backend instead.
set -u
[[ $# -eq 6 ]] || { sed -n 2,9p "$0"; exit 2; }
out=${1:A} tag=$2 ids=${3:A} follow=${4:A} chunk=$5 profile=$6
cd "${0:A:h}/../.."   # vortex-engine/
mkdir -p "$out"
bin=$(cargo test --release -p engine-backend --test real_logits --no-run 2>&1 \
  | sed -n 's/.*Executable tests\/real_logits.rs (\(.*\))$/\1/p' | tail -1)
[[ -n $bin && -x $bin ]] || { echo "could not build tests/real_logits.rs"; exit 2; }
python3 -I scripts/memory-sample.py real_logits > "$out/mem-$tag.jsonl" 2>&1 &
mp=$!
VORTEX_QWEN4_MODEL=${VORTEX_QWEN4_MODEL:-/Volumes/ARGUS5/AIPROJECTS/LLMario-models/qwen4-35b-a3b-gguf-ud-q4_k_xl/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf} \
VORTEX_REAL_BACKEND=${VORTEX_REAL_BACKEND:-metal} VORTEX_REAL_PROMPT=@$ids VORTEX_REAL_FOLLOW=@$follow \
VORTEX_REAL_CHUNK=$chunk VORTEX_REAL_PROFILE=$profile \
GUARD_LOG=$out/guard-$tag.log scripts/swap-guard.sh "$bin" --ignored --nocapture > "$out/out-$tag.txt" 2>&1
rc=$?
wait $mp
echo "rc $rc; output in $out/out-$tag.txt"
exit $rc
