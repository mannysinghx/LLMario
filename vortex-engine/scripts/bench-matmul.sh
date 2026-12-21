#!/bin/zsh
# Run from vortex-engine with L and VORTEX_QWEN4_MODEL set as for bench-grouped.sh.
set -eu
D=${1:-target/matmul}
mkdir -p "$D"
B=$L/build; c++ -std=c++17 -O3 -I"$L/ggml/include" scripts/matmul-metal.cpp "$B/ggml/src/libggml.a" "$B/ggml/src/libggml-cpu.a" "$B/ggml/src/ggml-blas/libggml-blas.a" "$B/ggml/src/ggml-metal/libggml-metal.a" "$B/ggml/src/libggml-base.a" -framework Accelerate -framework Metal -framework Foundation -o "$D/matmul"
GUARD_LOG=$D/guard-ggml.log scripts/swap-guard.sh "$D/matmul" "$VORTEX_QWEN4_MODEL" "$D" \
  blk.0.{attn_qkv_gate,ssm_out,hc_attn_down_inject,hc_attn_up,ffn_gate_shexp}.weight \
  blk.0.ffn_gate_exps.weight blk.24.ffn_gate_exps.weight blk.0.ffn_down_exps.weight \
  blk.16.ffn_down_exps.weight > "$D/ggml.txt" 2>"$D/ggml.log"
bin=$(cargo test --release -p engine-backend --lib --no-run 2>"$D/build.log"; sed -n 's/.*Executable .* (\(.*\))$/\1/p' "$D/build.log" | tail -1)
[[ -x "$bin" ]] || { tail -30 "$D/build.log"; exit 1; }
VORTEX_MATMUL_DIR="$D" GUARD_LOG="$D/guard-vortex.log" scripts/swap-guard.sh "$bin" isolated_metal_matmul --ignored --nocapture > "$D/vortex.txt" 2>&1
