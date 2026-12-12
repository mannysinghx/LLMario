#!/usr/bin/env bash
# Compiles the Vulkan kernels, shaders/vulkan/*.comp, to SPIR-V in shaders/vulkan/spv/.
#
# Usage: vortex-engine/scripts/build-shaders.sh [--check]
#
#   (no argument)  writes shaders/vulkan/spv/*.spv and spv/GLSLANG_VERSION
#   --check        compiles to a temporary directory and fails if a committed .spv differs from
#                  what its source compiles to, or if one is missing or left over
#
# The .spv files are committed, so building the engine needs no shader compiler; --check is
# what keeps them from drifting from the sources, and the local CI runs it.
#
# The compiler is glslangValidator: the one on PATH if there is one (the CI image has it),
# otherwise the one in the Docker image $VORTEX_VULKAN_IMAGE (default: the newest local
# vortex-ci-vulkan image). --check refuses to compare the output of a different glslang
# version than the one that wrote the committed files: versions do not produce equal bytes.
set -euo pipefail

HERE="$(cd "$(dirname "$0")/.." && pwd)"
SRC="$HERE/shaders/vulkan"
MODE="${1:-build}"
case "$MODE" in build|--check) ;; *) echo "usage: $0 [--check]" >&2; exit 2 ;; esac

if ! command -v glslangValidator >/dev/null 2>&1; then
  IMAGE="${VORTEX_VULKAN_IMAGE:-$(docker images --format '{{.Repository}}:{{.Tag}}' \
    --filter reference='vortex-ci-vulkan' | sort -V | tail -1)}"
  [ -n "$IMAGE" ] || { echo "build-shaders: no glslangValidator and no vortex-ci-vulkan image" >&2; exit 2; }
  # The source tree is mounted read-only for --check; no network in either mode.
  RO=""; [ "$MODE" = "--check" ] && RO=":ro"
  exec docker run --rm --network none -v "$HERE:/work$RO" "$IMAGE" \
    bash /work/scripts/build-shaders.sh "$@"
fi

VERSION="$(glslangValidator --version | sed -n 's/^Glslang Version: //p')"
if [ "$MODE" = "--check" ]; then
  OUT="$(mktemp -d)"
  trap 'rm -rf "$OUT"' EXIT
  WANT="$(cat "$SRC/spv/GLSLANG_VERSION" 2>/dev/null || true)"
  if [ "$WANT" != "$VERSION" ]; then
    echo "build-shaders: the committed SPIR-V was written by glslang '$WANT'; this is '$VERSION'." >&2
    echo "  Run the check with that version (the vortex-ci-vulkan image), or rebuild and commit." >&2
    exit 1
  fi
else
  OUT="$SRC/spv"
  mkdir -p "$OUT"
  rm -f "$OUT"/*.spv
fi

compile() {  # <output name> <source> [defines...]
  local name="$1" source="$2"; shift 2
  glslangValidator --quiet -V --target-env vulkan1.3 -I"$SRC" "$@" \
    -o "$OUT/$name.spv" "$SRC/$source" >/dev/null
}

compile fused_rmsnorm_residual rmsnorm.comp
compile rope_inplace rope.comp
compile kv_store kv_store.comp
compile paged_attention_v2 paged_attention.comp
compile paged_attention_combine paged_attention_combine.comp
compile swiglu swiglu.comp
compile half_selftest half_selftest.comp
compile fma_selftest fma_selftest.comp
compile loop_selftest loop_selftest.comp
for format in f32 f16 bf16 q4_0 q5_0 q8_0 q4_k q6_k; do
  compile "fused_dequant_gemv_$format" fused_dequant_gemv.comp "-DFORMAT=deq_$format"
  compile "fused_dequant_gemm_$format" fused_dequant_gemm.comp "-DFORMAT=deq_$format"
done
if command -v spirv-val >/dev/null 2>&1; then
  for f in "$OUT"/*.spv; do spirv-val --target-env vulkan1.3 "$f"; done
fi

if [ "$MODE" = "--check" ]; then
  status=0
  for f in "$OUT"/*.spv; do
    name="$(basename "$f")"
    if ! cmp -s "$f" "$SRC/spv/$name"; then
      echo "build-shaders: shaders/vulkan/spv/$name is not what its source compiles to" >&2
      status=1
    fi
  done
  for f in "$SRC"/spv/*.spv; do
    [ -e "$OUT/$(basename "$f")" ] || { echo "build-shaders: $(basename "$f") has no source" >&2; status=1; }
  done
  [ "$status" = 0 ] && echo "build-shaders: $(ls "$OUT"/*.spv | wc -l | tr -d ' ') SPIR-V files match their sources (glslang $VERSION)"
  exit "$status"
fi
echo "$VERSION" > "$OUT/GLSLANG_VERSION"
echo "build-shaders: wrote $(ls "$OUT"/*.spv | wc -l | tr -d ' ') SPIR-V files (glslang $VERSION)"
