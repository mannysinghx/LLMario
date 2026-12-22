#!/bin/bash
# Local CI for LLMario2. Owner rule (2026-10-30): CI runs on this Mac, never on GitHub.
#
# Usage: scripts/ci-local.sh [<commit>] [--only job,job] [--keep]
#
#   mac      LLMario2 unit tests on macOS, with pyobjc for the Studio window tests
#   linux    LLMario2 unit tests in a Linux container (portable package)
#   static   Python, shell, JavaScript and workflow syntax, local links, website files
#
# Every job tests a clean `git archive` of the commit, never the working tree. All jobs run at the
# same time. A full pass is recorded in <git common dir>/ci-local/<sha>.pass.
#
# Not covered here: the live model tests (set LLMARIO_TEST_QWEN and run test_engines from LLMario2)
# and the packaged Windows app, which .github/workflows/llmario2-standalone.yml builds and tests.
#
# Needs: Docker running, python3.13 and node. LLMARIO_CI_PYOBJC names a folder that already holds
# pyobjc-framework-WebKit; otherwise it and Pillow are installed once into ~/Library/Caches/llmario2-ci.
set -euo pipefail

# The tests need Tk, which the slim Python image lacks, and Pillow.
PILLOW=pillow==11.3.0
IMAGE=llmario2-ci:python3.13-pillow11.3.0
ALL="mac linux static"
die() { echo "ci-local: $*" >&2; exit 2; }

job_mac() {
  cd "$SRC/LLMario2"
  HOME="$RUN/home" PYTHONPATH="$PYOBJC" python3.13 -B -m unittest discover
}

job_linux() {
  docker run --rm --network none -v "$SRC:/src:ro" "$IMAGE" sh -c \
    'cp -R /src /work && cd /work/LLMario2 && python -B -m unittest discover'
}

job_static() {
  cd "$SRC"
  python3.13 -I - <<'PY'
import ast, re, sys
from pathlib import Path
from urllib.parse import unquote
bad = []
root = Path(".")
sources = sorted(root.rglob("*.py"))
for path in sources:
    try: ast.parse(path.read_text(encoding="utf-8"), str(path))
    except SyntaxError as error: bad.append(f"{path}: {error}")
def anchors(path):
    seen = set()
    for title in re.findall(r"^#+ +(.+?)\s*$", path.read_text(encoding="utf-8"), re.M):
        seen.add(re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", "-"))
    return seen
links = 0
# The logs describe files that existed at the time.
for path in sorted(root.rglob("*.md")):
    if path.parent == root / "docs": continue
    text = re.sub(r"```.*?```", "", path.read_text(encoding="utf-8"), flags=re.S)
    for link in re.findall(r"\]\(([^)\s]+)\)", text) + re.findall(r'(?:src|href)="([^"]+)"', text):
        if re.match(r"[a-z]+:", link): continue
        links += 1
        name, _, anchor = link.partition("#")
        target = path.parent / unquote(name) if name else path
        if not target.exists(): bad.append(f"{path}: missing {link}")
        elif anchor and target.suffix == ".md" and anchor not in anchors(target): bad.append(f"{path}: no heading for {link}")
page = (root / "website/index.html").read_text(encoding="utf-8")
ids = set(re.findall(r'\bid="([^"]+)"', page))
for link in re.findall(r'(?:src|href)="([^"]+)"', page):
    if link.startswith("#"):
        if link[1:] not in ids: bad.append(f"website: no section {link}")
    elif link.startswith("https://github.com/mannysinghx/LLMario/blob/main/"):
        links += 1
        if not (root / link.split("/blob/main/")[1]).exists(): bad.append(f"website: missing {link}")
    elif not re.match(r"[a-z]+:", link) and not (root / "website" / link.split("?")[0]).exists():
        bad.append(f"website: missing {link}")
copied = (root / "website/Dockerfile").read_text(encoding="utf-8")
for name in re.findall(r"\S+\.(?:html|css|js|svg)\b", copied):
    if not (root / "website" / name).exists(): bad.append(f"website/Dockerfile: missing {name}")
print(f"{len(sources)} Python files, {links} local links")
print("\n".join(bad))
sys.exit(bool(bad))
PY
  find LLMario2 scripts -name "*.sh" -o -name "*.command" | while read -r f; do bash -n "$f" || exit 1; done
  find website LLMario2/studio -name "*.js" | while read -r f; do node --check "$f" || exit 1; done
  ruby -ryaml -e 'ARGV.each { |f| YAML.load_file(f) }' .github/workflows/*.yml
  echo "shell, JavaScript and workflow syntax ok"
}

if [ "${1:-}" = __job ]; then "job_$2"; exit; fi

commit=HEAD only="" keep=0
while [ $# -gt 0 ]; do
  case $1 in
    --only) [ $# -ge 2 ] || die "--only needs a job list"; only=${2//,/ }; shift ;;
    --keep) keep=1 ;;
    -h|--help) sed -n '2,18p' "$0"; exit 0 ;;
    -*) die "unknown option $1" ;;
    *) commit=$1 ;;
  esac
  shift
done
jobs=${only:-$ALL}
for j in $jobs; do case " $ALL " in *" $j "*) ;; *) die "unknown job $j" ;; esac; done
REPO=$(git rev-parse --show-toplevel)
SHA=$(git -C "$REPO" rev-parse --verify "$commit^{commit}") || die "no commit $commit"
OUT=$(cd "$REPO" && cd "$(git rev-parse --git-common-dir)" && pwd)/ci-local
mkdir -p "$OUT"
RUN=$(mktemp -d "${TMPDIR:-/tmp}/llmario2-ci.XXXXXX")
trap '[ "$keep" = 1 ] && echo "ci-local: kept $RUN" || rm -rf "$RUN"' EXIT
SRC=$RUN/src
mkdir -p "$SRC" "$RUN/home"
git -C "$REPO" archive "$SHA" | tar -x -C "$SRC"

PYOBJC=${LLMARIO_CI_PYOBJC:-$HOME/Library/Caches/llmario2-ci/pyobjc}
case " $jobs " in *" mac "*)
  [ -d "$PYOBJC/WebKit" ] || python3.13 -m pip install -q --disable-pip-version-check \
    --target "$PYOBJC" "$PILLOW" -r "$SRC/LLMario2/requirements-mac-ui.txt" || die "could not install pyobjc" ;;
esac
case " $jobs " in *" linux "*) 
  docker info >/dev/null 2>&1 || die "Docker is not running"
  docker image inspect "$IMAGE" >/dev/null 2>&1 || printf 'FROM python:3.13-bookworm\nRUN pip install -q %s\n' "$PILLOW" |
    docker build -q -t "$IMAGE" - >/dev/null || die "could not build $IMAGE" ;;
esac
export SRC RUN PYOBJC IMAGE

echo "ci-local: $SHA ($jobs)"
started=$SECONDS
for j in $jobs; do
  ( rc=0; bash "$SRC/scripts/ci-local.sh" __job "$j" >"$OUT/$SHA.$j.log" 2>&1 || rc=$?; echo "$rc" >"$RUN/$j.rc" ) &
done
wait
failed=0 report=""
for j in $jobs; do
  rc=$(cat "$RUN/$j.rc" 2>/dev/null || echo 1)
  detail=$(grep -E '^(Ran |OK|FAILED|[0-9]+ Python)' "$OUT/$SHA.$j.log" | tr '\n' ' ' || true)
  # A test job that ran nothing is not a pass.
  case $j in mac|linux) grep -qE '^Ran [1-9]' "$OUT/$SHA.$j.log" || rc=1 ;; esac
  if [ "$rc" = 0 ]; then result=pass; else result=FAIL; failed=1; fi
  report+=$(printf '%-7s %-5s %s' "$j" "$result" "$detail")$'\n'
done
printf '%s' "$report"
if [ "$failed" = 1 ]; then echo "ci-local: FAIL $SHA (logs: $OUT/$SHA.<job>.log)"; exit 1; fi
echo "ci-local: PASS $SHA in $((SECONDS - started))s"
if [ -n "$only" ]; then echo "ci-local: partial run, not recorded as a pass"; exit 0; fi
{ echo "commit $SHA"; echo "date $(date -u +%Y-%m-%dT%H:%M:%SZ)"; printf '%s' "$report"; } >"$OUT/$SHA.pass"
echo "ci-local: recorded $OUT/$SHA.pass"
