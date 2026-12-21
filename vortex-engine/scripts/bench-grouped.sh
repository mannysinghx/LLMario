#!/bin/zsh
# Run from vortex-engine on macOS. Requires a static llama.cpp b13132 build,
# the Qwen4-35B-A3B UD-Q4_K_XL GGUF pair and sufficient memory for 36 GB.
# L=/path/to/llama.cpp VORTEX_QWEN4_MODEL=/path/to/shard1 scripts/bench-grouped.sh [out]
# VORTEX_BENCH_SIMD=1 compares grouped alone with grouped + both SIMD paths.
# VORTEX_BENCH_TILES=1 compares 8B.4 with 8B.6 (all earlier fast paths on).
# VORTEX_BENCH_FUSION=1 compares 8B.6 with 8B.7 (only fusion changes).
# VORTEX_BENCH_ATTENTION=1 compares 8B.7 with 8B.8 (only attention changes).
# VORTEX_BENCH_NARROW=1 compares 8B.8 with 8B.9 (only narrow Q8 changes).
# VORTEX_BENCH_GATE=1 compares 8B.9 with 8B.10 (only paired gate changes).
# VORTEX_BENCH_LARGE=1 compares 8B.10 with 8B.11 (only large Q8 changes).
# VORTEX_BENCH_RESIDENCY=1 compares 8B.11 with 8B.12 (early weight residency).
# VORTEX_BENCH_WARM=1 compares 8B.12 and 8B.13 with three timed
# prefills following one warmup in each loaded process.
# VORTEX_BENCH_SPLIT_Q8=1 compares 8B.13 and 8B.14 with the same warm protocol.
set -eu
split_q8=${VORTEX_BENCH_SPLIT_Q8:-0}
[[ $split_q8 == 0 || $split_q8 == 1 ]] || exit 2
warm=${VORTEX_BENCH_WARM:-0}
[[ $warm == 0 || $warm == 1 ]] || exit 2
if [[ $split_q8 == 1 ]]; then warm=1; fi
export VORTEX_DELTA_ROWS=0 VORTEX_REAL_REPEATS=1 VORTEX_SPLIT_Q8=0
resident=${VORTEX_BENCH_RESIDENCY:-0}
[[ $resident == 0 || $resident == 1 ]] || exit 2
large=${VORTEX_BENCH_LARGE:-0}
[[ $large == 0 || $large == 1 ]] || exit 2
paired=${VORTEX_BENCH_GATE:-0}
[[ $paired == 0 || $paired == 1 ]] || exit 2
narrow=${VORTEX_BENCH_NARROW:-0}
[[ $narrow == 0 || $narrow == 1 ]] || exit 2
attention=${VORTEX_BENCH_ATTENTION:-0}
[[ $attention == 0 || $attention == 1 ]] || exit 2
fusion=${VORTEX_BENCH_FUSION:-0}
[[ $fusion == 0 || $fusion == 1 ]] || exit 2
tiles=${VORTEX_BENCH_TILES:-0}
[[ $tiles == 0 || $tiles == 1 ]] || exit 2
compare=${VORTEX_BENCH_SIMD:-0}
[[ $compare == 0 || $compare == 1 ]] || exit 2
: ${L:?set L to the built llama.cpp checkout}
: ${VORTEX_QWEN4_MODEL:?set VORTEX_QWEN4_MODEL to shard one}
D=${1:-target/bench8b}
mkdir -p "$D"
P=docs/real-qwen4
ids=$P/ids-dense-2000.txt
follow=$P/follow-dense-2000.txt
B=$L/build
cc -O3 -Wno-deprecated-declarations -I"$L/include" -I"$L/ggml/include" scripts/llamacpp-prefill.c \
  "$B/src/libllama.a" "$B/ggml/src/libggml.a" "$B/ggml/src/libggml-cpu.a" \
  "$B/ggml/src/ggml-blas/libggml-blas.a" "$B/ggml/src/ggml-metal/libggml-metal.a" \
  "$B/ggml/src/libggml-base.a" -framework Accelerate -framework Metal -framework Foundation -lc++ -o "$D/llama-prefill"
export VORTEX_REAL_BACKEND=metal VORTEX_REAL_CONCURRENCY=1 VORTEX_REAL_ADVICE=1 VORTEX_REAL_CONTEXT=2048
# One warmup per path, then rotate first/second/third position.
order=(base0 group0 llama0 group1 base1 llama1 base2 llama2 group2 llama3 group3 base3)
if [[ $warm == 1 ]]; then
  resident=1
  export VORTEX_REAL_REPEATS=4 VORTEX_HOST_TIMING=0
  order=(group1 base1 llama1 base2 llama2 group2 llama3 group3 base3)
fi
for tag in "${order[@]}"; do
  if [[ $tag == llama* ]]; then
    GUARD_LOG="$D/guard-$tag.log" scripts/swap-guard.sh "$D/llama-prefill" "$VORTEX_QWEN4_MODEL" "$ids" "$follow" > "$D/out-$tag.txt" 2>&1
    grep -q 'offloaded 42/42 layers to GPU' "$D/out-$tag.txt"
  else
    grouped=$compare
    simd=0
    tuned=0
    export VORTEX_FUSED_MOE=0
    export VORTEX_TOKEN_MAJOR_ATTENTION=0
    export VORTEX_NARROW_Q8=0
    export VORTEX_PAIRED_GATE=0
    export VORTEX_LARGE_Q8=0
    export VORTEX_RESIDENT_WEIGHTS=0
    if [[ $resident == 1 ]]; then
      grouped=1
      simd=1
      tuned=1
      export VORTEX_FUSED_MOE=1 VORTEX_TOKEN_MAJOR_ATTENTION=1 VORTEX_NARROW_Q8=1 VORTEX_PAIRED_GATE=1 VORTEX_LARGE_Q8=1
      if [[ $warm == 1 ]]; then
        export VORTEX_RESIDENT_WEIGHTS=1 VORTEX_DELTA_ROWS=0
        if [[ $split_q8 == 1 ]]; then
          export VORTEX_DELTA_ROWS=1 VORTEX_SPLIT_Q8=0
          if [[ $tag == group* ]]; then export VORTEX_SPLIT_Q8=1; fi
        elif [[ $tag == group* ]]; then
          export VORTEX_DELTA_ROWS=1
        fi
      elif [[ $tag == group* ]]; then
        export VORTEX_RESIDENT_WEIGHTS=1
      fi
    elif [[ $large == 1 ]]; then
      grouped=1
      simd=1
      tuned=1
      export VORTEX_FUSED_MOE=1 VORTEX_TOKEN_MAJOR_ATTENTION=1 VORTEX_NARROW_Q8=1 VORTEX_PAIRED_GATE=1
      if [[ $tag == group* ]]; then export VORTEX_LARGE_Q8=1; fi
    elif [[ $paired == 1 ]]; then
      grouped=1
      simd=1
      tuned=1
      export VORTEX_FUSED_MOE=1 VORTEX_TOKEN_MAJOR_ATTENTION=1 VORTEX_NARROW_Q8=1
      if [[ $tag == group* ]]; then export VORTEX_PAIRED_GATE=1; fi
    elif [[ $narrow == 1 ]]; then
      grouped=1
      simd=1
      tuned=1
      export VORTEX_FUSED_MOE=1 VORTEX_TOKEN_MAJOR_ATTENTION=1
      if [[ $tag == group* ]]; then export VORTEX_NARROW_Q8=1; fi
    elif [[ $attention == 1 ]]; then
      grouped=1
      simd=1
      tuned=1
      export VORTEX_FUSED_MOE=1
      if [[ $tag == group* ]]; then export VORTEX_TOKEN_MAJOR_ATTENTION=1; fi
    elif [[ $fusion == 1 ]]; then
      grouped=1
      simd=1
      tuned=1
      if [[ $tag == group* ]]; then export VORTEX_FUSED_MOE=1; fi
    elif [[ $tiles == 1 ]]; then
      grouped=1
      simd=1
      if [[ $tag == group* ]]; then tuned=1; fi
    elif [[ $tag == group* ]]; then
      grouped=1
      simd=$compare
    fi
    export VORTEX_SIMD_DELTA=$simd VORTEX_SIMD_Q8=$simd
    export VORTEX_WIDE_Q8=$tuned VORTEX_ADAPTIVE_MOE=$tuned
    echo "$tag grouped=$grouped simd=$simd tuned=$tuned fusion=$VORTEX_FUSED_MOE attention=$VORTEX_TOKEN_MAJOR_ATTENTION narrow=$VORTEX_NARROW_Q8 paired=$VORTEX_PAIRED_GATE large=$VORTEX_LARGE_Q8 resident=$VORTEX_RESIDENT_WEIGHTS"
    VORTEX_REAL_GROUPED=$grouped "$P/run-real.sh" "$D" "$tag" "$ids" "$follow" 512 0
  fi
  if [[ $resident == 1 && ( $tag == group* || $warm == 1 && $tag == base* ) ]]; then
    grep -q 'Metal residency requested=true' "$D/out-$tag.txt" || { echo "Residency unavailable"; exit 1; }
  fi
  echo "$tag $(grep 'prompt of 2000 tokens' "$D/out-$tag.txt")"
done
if [[ $warm == 1 ]]; then
  python3 -I scripts/summarize-warm.py "$D" "$split_q8" > "$D/warm.json"
else
  python3 -I scripts/summarize-grouped.py "$D"
fi
