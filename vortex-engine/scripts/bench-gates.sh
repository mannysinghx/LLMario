#!/bin/zsh
# Run from vortex-engine with L and VORTEX_QWEN4_MODEL as for bench-grouped.sh.
set -eu
D=${1:-target/gates}
mkdir -p "$D"
B=$L/build
c++ -std=c++17 -O3 -I"$L/ggml/include" scripts/matmul-metal.cpp \
  "$B/ggml/src/libggml.a" "$B/ggml/src/libggml-cpu.a" \
  "$B/ggml/src/ggml-blas/libggml-blas.a" "$B/ggml/src/ggml-metal/libggml-metal.a" \
  "$B/ggml/src/libggml-base.a" -framework Accelerate -framework Metal -framework Foundation -o "$D/matmul"
"$D/matmul" "$VORTEX_QWEN4_MODEL" --gate-offsets > "$D/offsets.txt"
cargo test --release -p engine-backend --lib --no-run 2>"$D/build.log" || {
  tail -25 "$D/build.log"
  exit 1
}
bin=$(sed -n 's/.*Executable .* (\(.*\))$/\1/p' "$D/build.log" | tail -1)
[[ -x "$bin" ]] || { tail -25 "$D/build.log"; exit 1; }
VORTEX_GATE_OFFSETS="$D/offsets.txt" GUARD_LOG="$D/guard.log" scripts/swap-guard.sh \
  "$bin" isolated_fused_gates --ignored --nocapture > "$D/gates.txt" 2>&1
