#!/usr/bin/env bash
# Local CI for vortex-engine: the three commands of CLAUDE.md §6 and the device tests on one
# commit, on this Mac and in a Linux container. CI for this repository runs on the local machine,
# never on GitHub.
#
# Usage: vortex-engine/scripts/ci-local.sh [<commit>] [--only macos|linux] [--keep]
#
#   <commit>  commit to check (default HEAD), resolved to a full sha
#   --only    run one leg (a partial run is never recorded as a pass)
#   --keep    leave the throwaway directory and container in place for debugging
#
# Legs
#   macos  native, in a throwaway directory
#   linux  Docker, arm64 (so x86_64-only code is not compiled or tested by either leg)
# Each leg runs, inside vortex-engine/:
#   cargo fmt --all -- --check
#   cargo clippy --workspace --all-targets --locked -- -D warnings
#   cargo test --workspace --locked
#   cargo test --release -p engine-backend --locked --test zero_alloc   (the decode loop allocates
#       nothing; Metal's count is only asserted in a release build)
#   cargo test --release -p engine-scheduler --locked --test zero_alloc   (the same for the
#       engine's two threads, scheduler and speculation included)
#   the Vulkan device tests, which `cargo test` leaves ignored: the backend's own, its parity
#       with the CPU reference, its zero-allocation decode loop, the engine and the launcher on
#       Vulkan; and, on the Mac only, the Gate 4 test (8 concurrent streams sharing a 4k-token
#       prompt) on Vulkan: Mesa's software driver cannot compute a context that long.
#       The ignored Metal experiments need separate inputs. Run the residency test
#       with VORTEX_RESIDENCY_DIR and use bench-matmul.sh and bench-gates.sh for Qwen4.
# The Linux leg also runs scripts/build-shaders.sh --check (the committed SPIR-V is what the
# kernels' sources compile to). Vulkan on Linux is Mesa's software driver, in the image
# vortex-ci-vulkan:<version>. On the Mac it is MoltenVK through the loader VORTEX_VULKAN_LOADER
# names, or Homebrew's if that is unset (brew install molten-vk vulkan-loader); with neither, the
# macOS leg does not run the Vulkan tests, and its result line and the pass record say so.
# A leg also fails if its log has any line starting with "warning".
#
# How it works (the same conventions as the repository's scripts/ci-local.sh)
#   - Source is `git archive <sha> vortex-engine`, extracted with fresh mtimes. The working tree
#     is never built, so uncommitted changes cannot make a run pass or fail.
#   - Toolchain: the Rust version of the local rust:1-bookworm image, on both legs. The image is
#     pulled only if it is missing (VORTEX_CI_PULL=1 refreshes it). The Linux leg uses
#     vortex-ci-vulkan:<version>: llmario-ci-rust:<version>, the image scripts/ci-local.sh builds
#     (rustfmt, clippy, jq), plus Mesa's Vulkan drivers and the GLSL compiler. Both are built here
#     if absent (the second downloads Debian packages). The macOS leg needs that Rust version in
#     rustup.
#   - Caches: the named volumes llmario-ci-cargo-home-cache (shared with scripts/ci-local.sh)
#     and vortex-ci-linux-target-cache; on the Mac, $VORTEX_CI_CACHE/target-macos
#     (default ~/Library/Caches/vortex-ci).
#   - Logs: <git common dir>/ci-local/vortex-<sha>.<leg>.log. A full run where both legs pass
#     writes vortex-<sha>.pass there (commit, UTC date, per-leg result and test counts).
#
# Needs: Docker running, rustup, git. Written for macOS's /bin/bash 3.2.
set -euo pipefail

BASE_IMAGE="rust:1-bookworm"
STEPS=(
  'cargo fmt --all -- --check'
  'cargo clippy --workspace --all-targets --locked -- -D warnings'
  'cargo test --workspace --locked'
  'cargo test --release -p engine-backend --locked --test zero_alloc'
  'cargo test --release -p engine-scheduler --locked --test zero_alloc'
)
VULKAN_STEPS=(
  # Select Vulkan unit tests by module. The parity integration test has no module prefix.
  'cargo test -p engine-backend --locked --lib -- vulkan:: --ignored --test-threads=1'
  'cargo test -p engine-backend --locked --test vulkan_parity -- --ignored --test-threads=1'
  'cargo test --release -p engine-backend --locked --test zero_alloc -- --ignored'
  'cargo test -p engine-scheduler --locked --test launch --test devices -- --ignored'
)
# Gate 4 on Vulkan needs a context of 4,200 tokens. Mesa 22's llvmpipe, the Linux leg's
# driver, ends a kernel's loops after 65,535 rounds, which is 1,235 tokens with the test
# model; the backend refuses longer contexts there (PROGRESS, finding 21). So only the Mac
# runs it, on MoltenVK.
MAC_VULKAN_STEPS=(
  'cargo test -p engine-server --locked --test gate4 -- --ignored'
)
BREW_VULKAN_LOADER=/opt/homebrew/lib/libvulkan.dylib

log() { printf '%s %s\n' "$(date -u +%H:%M:%S)" "$*"; }
die() { echo "vortex ci-local: $*" >&2; exit 2; }

COMMIT=HEAD; ONLY=""; KEEP=0
while [ $# -gt 0 ]; do
  case $1 in
    --only) [ $# -ge 2 ] || die "--only needs macos or linux"; ONLY=$2; shift 2 ;;
    --keep) KEEP=1; shift ;;
    -h|--help) sed -n '2,45p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    -*) die "unknown option $1" ;;
    *) COMMIT=$1; shift ;;
  esac
done
case $ONLY in ""|macos|linux) ;; *) die "--only takes macos or linux, not '$ONLY'" ;; esac

REPO=$(git rev-parse --show-toplevel) || die "not inside a git repository"
SHA=$(git -C "$REPO" rev-parse --verify "$COMMIT^{commit}") || die "unknown commit $COMMIT"
git -C "$REPO" cat-file -e "$SHA:vortex-engine/Cargo.toml" 2>/dev/null \
  || die "$SHA has no vortex-engine/Cargo.toml"
OUT="$(cd "$REPO" && cd "$(git rev-parse --git-common-dir)" && pwd)/ci-local"
mkdir -p "$OUT"
RUN_ID="$(date -u +%Y%m%dT%H%M%S)-$$"
RUNDIR=$(mktemp -d "${TMPDIR:-/tmp}/vortex-ci.XXXXXX")
CACHE="${VORTEX_CI_CACHE:-$HOME/Library/Caches/vortex-ci}"
CONTAINER="vortex-ci-$RUN_ID"

cleanup() {
  rc=$?
  if [ "$KEEP" = 1 ]; then
    echo "vortex ci-local: --keep: left $RUNDIR and container $CONTAINER (if started)"
  else
    docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
    rm -rf "$RUNDIR"
  fi
  exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

echo "vortex ci-local: $SHA ($(git -C "$REPO" log -1 --format=%s "$SHA"))"

docker info >/dev/null 2>&1 || die "Docker is not running"
if [ "${VORTEX_CI_PULL:-0}" = 1 ] || ! docker image inspect "$BASE_IMAGE" >/dev/null 2>&1; then
  log "pulling $BASE_IMAGE"
  docker pull -q "$BASE_IMAGE" >/dev/null || die "docker pull $BASE_IMAGE failed"
fi
RUST_VERSION=$(docker run --rm "$BASE_IMAGE" rustc --version | awk '{print $2}')
[ -n "$RUST_VERSION" ] || die "could not read the Rust version from $BASE_IMAGE"
IMAGE="llmario-ci-rust:$RUST_VERSION"
VULKAN_IMAGE="vortex-ci-vulkan:$RUST_VERSION"
log "Rust $RUST_VERSION"

# Which Vulkan loader the macOS leg uses, if any.
MAC_VULKAN_LOADER="${VORTEX_VULKAN_LOADER:-}"
if [ -z "$MAC_VULKAN_LOADER" ] && [ -e "$BREW_VULKAN_LOADER" ]; then
  MAC_VULKAN_LOADER=$BREW_VULKAN_LOADER
fi

# counts <log>: "N passed, N failed, N ignored (N suites)" summed over the log's test results.
counts() {
  awk '/^test result:/ { p += $4; f += $6; ig += $8; t++ }
       END { printf "%d passed, %d failed, %d ignored (%d suites)", p, f, ig, t }' "$1"
}

run_macos() {
  local src="$RUNDIR/macos/src" step
  rustup run "$RUST_VERSION" cargo clippy --version >/dev/null 2>&1 \
    && rustup run "$RUST_VERSION" cargo fmt --version >/dev/null 2>&1 \
    || { echo "Rust $RUST_VERSION with clippy and rustfmt is not installed; run:"
         echo "  rustup toolchain install $RUST_VERSION --profile minimal --component clippy,rustfmt"
         return 1; }
  mkdir -p "$src" "$RUNDIR/macos/home" "$CACHE/target-macos" || return 1
  git -C "$REPO" archive "$SHA" vortex-engine | tar -xm -C "$src" || return 1
  (
    export CARGO_HOME="${CARGO_HOME:-$HOME/.cargo}" RUSTUP_HOME="${RUSTUP_HOME:-$HOME/.rustup}"
    export PATH="$CARGO_HOME/bin:$PATH" HOME="$RUNDIR/macos/home"
    export RUSTUP_TOOLCHAIN="$RUST_VERSION" CARGO_TARGET_DIR="$CACHE/target-macos"
    export CARGO_TERM_COLOR=never CARGO_INCREMENTAL=0 CI=true
    cd "$src/vortex-engine" || exit 1
    rustc --version || exit 1
    # A leg is called from an `if`, where `set -e` does nothing: each step's failure has to
    # end the leg by hand, or the steps after it would run and the last one's result would be
    # the leg's.
    for step in "${STEPS[@]}"; do
      printf '\n==> [%s] %s\n' "$(date -u +%H:%M:%S)" "$step"
      bash -eo pipefail -c "$step" || exit 1
    done
    if [ -n "$MAC_VULKAN_LOADER" ]; then
      export VORTEX_VULKAN_LOADER="$MAC_VULKAN_LOADER"
      for step in "${VULKAN_STEPS[@]}" "${MAC_VULKAN_STEPS[@]}"; do
        printf '\n==> [%s] %s\n' "$(date -u +%H:%M:%S)" "$step"
        bash -eo pipefail -c "$step" || exit 1
      done
    else
      printf '\n==> Vulkan tests not run: no Vulkan loader on this Mac\n'
    fi
  )
}

run_linux() {
  local step
  if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    echo "building $IMAGE (rustfmt, clippy, jq)"
    docker build -q --label llmario-ci.image=1 -t "$IMAGE" - <<EOF
FROM $BASE_IMAGE
RUN rustup component add rustfmt clippy \\
 && apt-get update && apt-get install -y --no-install-recommends jq \\
 && rm -rf /var/lib/apt/lists/*
EOF
    docker image inspect "$IMAGE" >/dev/null 2>&1 || return 1
  fi
  if ! docker image inspect "$VULKAN_IMAGE" >/dev/null 2>&1; then
    echo "building $VULKAN_IMAGE (Mesa Vulkan drivers, glslang, spirv-tools)"
    docker build -q --label llmario-ci.image=1 -t "$VULKAN_IMAGE" - <<EOF
FROM $IMAGE
RUN apt-get update && apt-get install -y --no-install-recommends \\
      mesa-vulkan-drivers libvulkan1 vulkan-tools glslang-tools spirv-tools
EOF
    docker image inspect "$VULKAN_IMAGE" >/dev/null 2>&1 || return 1
  fi
  docker run -d --name "$CONTAINER" \
    -v llmario-ci-cargo-home-cache:/cargo-home \
    -v vortex-ci-linux-target-cache:/target \
    -e CARGO_HOME=/cargo-home -e CARGO_TARGET_DIR=/target -e XDG_RUNTIME_DIR=/tmp \
    -e CARGO_TERM_COLOR=never -e CARGO_INCREMENTAL=0 -e CI=true \
    -e PATH=/cargo-home/bin:/usr/local/cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    "$VULKAN_IMAGE" sleep infinity >/dev/null || return 1
  docker exec "$CONTAINER" mkdir -p /src || return 1
  git -C "$REPO" archive "$SHA" vortex-engine | docker exec -i "$CONTAINER" tar -xm -C /src \
    || return 1
  docker exec "$CONTAINER" sh -c 'uname -sm; rustc --version' || return 1
  for step in 'scripts/build-shaders.sh --check' "${STEPS[@]}" "${VULKAN_STEPS[@]}"; do
    printf '\n==> [%s] %s\n' "$(date -u +%H:%M:%S)" "$step"
    docker exec "$CONTAINER" bash -eo pipefail -c "cd /src/vortex-engine && $step" || return 1
  done
  printf '\n==> Gate 4 on Vulkan is not run on this driver (it ends loops early); the macOS leg runs it\n'
}

LEGS="macos linux"
[ -z "$ONLY" ] || LEGS=$ONLY
[ -n "$ONLY" ] || rm -f "$OUT/vortex-$SHA.pass"   # a full run replaces the commit's pass
failed=0; summary=""
for leg in $LEGS; do
  leg_log="$OUT/vortex-$SHA.$leg.log"
  log "$leg: started (log: $leg_log)"
  if "run_$leg" >"$leg_log" 2>&1; then result=PASS; else result=FAIL; fi
  # `-D warnings` covers rustc and clippy only; cargo's own warnings (about the manifests, for
  # example) do not fail a command, so any warning line in the log fails the leg here.
  warnings=$(grep -c '^warning' "$leg_log" || true)
  if [ "$warnings" != 0 ]; then result=FAIL; fi
  # A second guard on the first: no failed test result may be in a passing leg's log.
  if grep -q '^test result: FAILED' "$leg_log"; then result=FAIL; fi
  if [ "$result" = FAIL ]; then failed=1; fi
  vulkan="Vulkan tests run"
  if [ "$leg" = macos ] && [ -z "$MAC_VULKAN_LOADER" ]; then vulkan="Vulkan tests NOT run (no loader)"; fi
  line="$leg: $result, $(counts "$leg_log"), $warnings warning lines, $vulkan"
  log "$line"
  summary="$summary$line
"
  if [ "$result" = FAIL ]; then tail -n 40 "$leg_log"; fi
done

if [ "$failed" = 1 ]; then
  echo "vortex ci-local: FAIL on $SHA"
  exit 1
fi
if [ -z "$ONLY" ]; then
  {
    echo "commit: $SHA"
    echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "rust: $RUST_VERSION"
    printf '%s' "$summary"
  } >"$OUT/vortex-$SHA.pass"
  echo "vortex ci-local: PASS on $SHA (record: $OUT/vortex-$SHA.pass)"
else
  echo "vortex ci-local: $ONLY leg passed on $SHA (partial run, not recorded as a pass)"
fi
