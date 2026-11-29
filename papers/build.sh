#!/usr/bin/env bash
# build.sh — compile every Typst entry-point document in this repository to PDF.
#
#   ./build.sh                 # rebuild only what changed (incremental, via typst --deps)
#   ./build.sh --force         # rebuild everything
#   ./build.sh -j 4            # compile up to 4 documents concurrently
#   ./build.sh --only essay    # only documents whose name matches *essay*
#   ./build.sh --all           # also build the git-ignored _temp/ documents (stale scratch)
#   ./build.sh --figures       # regenerate SVG figures (python generators) first
#   ./build.sh --clean         # delete generated PDFs and the .build cache
#   ./build.sh --list          # show what would be built
#
# An "entry point" is a *.typ file that owns the document setup, i.e. contains a
# column-0 `#show: conf.with(`. Library files such as lib.typ and
# minimal_core_shared.typ are therefore skipped automatically (lib.typ says so
# itself in its header comment).
#
# Exit status: 0 if every document compiled, 1 if any failed.

set -uo pipefail

cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" || exit 1

BUILD=".build"
FORCE=0
JOBS=1
LIST_ONLY=0
CLEAN=0
ALL=0
FIGURES=0
QUIET=0
ONLY=""
EXTRA_TYPST=()

usage() {
  awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "${BASH_SOURCE[0]}"
}

die() { printf 'error: %s\n' "$*" >&2; exit 1; }

while (($#)); do
  case $1 in
    -f|--force)   FORCE=1 ;;
    -j|--jobs)    JOBS=${2:?-j needs a number}; shift ;;
    -l|--list)    LIST_ONLY=1 ;;
    -c|--clean)   CLEAN=1 ;;
    -a|--all)     ALL=1 ;;
    -g|--figures) FIGURES=1 ;;
    -q|--quiet)   QUIET=1 ;;
    -o|--only)    ONLY=${2:?--only needs a pattern}; shift ;;
    -h|--help)    usage; exit 0 ;;
    --)           shift; EXTRA_TYPST=("$@"); break ;;
    *)            die "unknown option: $1 (try --help)" ;;
  esac
  shift
done

[[ $JOBS =~ ^[0-9]+$ ]] && ((JOBS > 0)) || die "-j expects a positive integer"

command -v typst >/dev/null 2>&1 || die "typst not found on PATH"

# ---------------------------------------------------------------- entry points

detect() {           # detect <dir> -> relative paths of documents in <dir>
  local dir=$1 f
  for f in "$dir"/*.typ; do
    [[ -e $f ]] || continue
    grep -qE '^#show:[[:space:]]*conf\.with' "$f" && printf '%s\n' "${f#./}"
  done
}

mapfile -t DOCS < <(detect .)
if [[ -d extras ]]; then mapfile -t -O "${#DOCS[@]}" DOCS < <(detect extras); fi
if ((ALL)) && [[ -d _temp ]]; then mapfile -t -O "${#DOCS[@]}" DOCS < <(detect _temp); fi

if [[ -n $ONLY ]]; then
  filtered=()
  for d in "${DOCS[@]}"; do
    [[ $d == *$ONLY* ]] && filtered+=("$d")   # substring/glob match on the path
  done
  DOCS=("${filtered[@]}")
fi

if ((${#DOCS[@]} == 0)); then
  [[ -n $ONLY ]] && die "no document matches --only '$ONLY'"
  die "no Typst entry points found"
fi

if ((LIST_ONLY)); then
  printf '%s\n' "${DOCS[@]}"
  exit 0
fi

# ---------------------------------------------------------------------- helpers

deps_paths() {       # deps_paths <deps.json> -> one dependency path per line
  # typst writes {"inputs": [...], "outputs": [...]}
  if command -v jq >/dev/null 2>&1 \
     && jq -r 'if type == "object" then (.inputs // [])[] else .[] end' -- "$1" 2>/dev/null; then
    return 0
  fi
  sed -n 's/.*"inputs"[[:space:]]*:[[:space:]]*\[\([^]]*\)\].*/\1/p' -- "$1" 2>/dev/null \
    | grep -o '"[^"]*"' | tr -d '"'
}

needs_rebuild() {    # needs_rebuild <pdf> <deps.json>; 0 = yes, it is stale
  local pdf=$1 deps=$2 f
  [[ -f $pdf ]] || return 0
  [[ -f $deps ]] || return 0
  while IFS= read -r f; do
    [[ -n $f ]] || continue
    [[ -e $f ]] || return 0                                   # dependency vanished
    [[ -n $(find "$f" -newer "$pdf" -print -quit 2>/dev/null) ]] && return 0
  done < <(deps_paths "$deps")
  return 1
}

human_size() {
  local f=$1
  du -h -- "$f" 2>/dev/null | cut -f1
}

mkdir -p "$BUILD"

# ---------------------------------------------------------------------- figures

if ((FIGURES)); then
  # Figure generators need matplotlib; prefer an explicit interpreter, then a
  # nearby virtualenv, then the system python3.
  figures_python=""
  for cand in "${PYTHON:-}" .venv/bin/python ../.venv/bin/python \
              ../code/packages/.venv/bin/python ../code/.venv/bin/python \
              /mnt/Data2/data/research/geomsteer/.venv/bin/python \
              "$(command -v python3 2>/dev/null || true)"; do
    if [[ -n $cand && -x $cand ]] && "$cand" -c "import matplotlib" >/dev/null 2>&1; then
      figures_python=$cand
      break
    fi
  done
  [[ -n $figures_python ]] || figures_python=$(command -v python3) \
    || die "--figures needs python3 (or set PYTHON=/path/to/python)"

  ((QUIET)) || printf 'regenerating figures with %s\n' "$figures_python"
  while IFS= read -r gen; do
    ((QUIET)) || printf '  %s\n' "$gen"
    if ! "$figures_python" "$gen" >"$BUILD/figures.log" 2>&1; then
      printf 'warning: figure generator failed: %s (continuing; existing SVGs kept)\n' "$gen" >&2
      tail -n 10 "$BUILD/figures.log" >&2
    fi
  done < <(find . -maxdepth 3 -name 'generate_*.py' -not -path './_temp/*' | sort)
fi

# ------------------------------------------------------------------------ clean

if ((CLEAN)); then
  for d in "${DOCS[@]}"; do
    pdf="${d%.typ}.pdf"
    [[ -f $pdf ]] && { rm -f -- "$pdf"; ((QUIET)) || printf 'removed %s\n' "$pdf"; }
  done
  rm -rf -- "$BUILD"
  ((QUIET)) || printf 'cleaned %d document(s) and %s/\n' "${#DOCS[@]}" "$BUILD"
  exit 0
fi

# ------------------------------------------------------------------------ build

build_one() {
  local src=$1
  local name; name=$(basename "${src%.typ}")
  local key="${src%.typ}"; key="${key#./}"; key="${key//\//__}"
  local pdf="${src%.typ}.pdf"
  local deps="$BUILD/$key.deps.json"
  local log="$BUILD/$key.log"
  local status="$BUILD/$key.status"
  local start end ms

  if ((!FORCE)) && ! needs_rebuild "$pdf" "$deps"; then
    printf 'skip\t%s\t0\tup-to-date\n' "$name" >"$status"
    return 0
  fi

  start=$(date +%s%3N)
  if typst compile --root . --deps "$deps" "${EXTRA_TYPST[@]}" "$src" "$pdf" >"$log" 2>&1; then
    end=$(date +%s%3N); ms=$((end - start))
    printf 'ok\t%s\t%s\t%s\n' "$name" "$ms" "$(human_size "$pdf")" >"$status"
    return 0
  else
    end=$(date +%s%3N); ms=$((end - start))
    rm -f -- "$deps"            # force a real rebuild next run
    printf 'fail\t%s\t%s\tsee %s\n' "$name" "$ms" "$log" >"$status"
    return 1
  fi
}

run_all() {
  local d
  for d in "${DOCS[@]}"; do
    if ((JOBS > 1)); then
      build_one "$d" &
      while (($(jobs -rp | wc -l) >= JOBS)); do wait -n; done
    else
      build_one "$d"
    fi
  done
  ((JOBS > 1)) && wait
}

((QUIET)) || printf 'typst %s  \u2022  %d document(s)  \u2022  %d job(s)\n\n' \
  "$(typst --version | awk '{print $2}')" "${#DOCS[@]}" "$JOBS"

run_all

# ---------------------------------------------------------------------- summary

ok=0 fail=0 skip=0
failed=()
if ((!QUIET)); then
  printf '\n%-34s %-8s %7s %9s\n' "document" "status" "time" "size"
  printf '%s\n' "$(printf '%.0s-' {1..62})"
fi

for d in "${DOCS[@]}"; do
  name=$(basename "${d%.typ}")
  key="${d%.typ}"; key="${key#./}"; key="${key//\//__}"
  status_file="$BUILD/$key.status"
  if [[ -f $status_file ]]; then
    IFS=$'\t' read -r st _ ms size <"$status_file"
  else
    st=fail; ms=0; size="no result"
  fi
  case $st in
    ok)   ((ok++));   if ((ms > 0)); then ms="$((ms / 1000)).$((ms % 1000 / 100))s"; else ms="-"; fi ;;
    skip) ((skip++)); ms="-" ;;
    *)    ((fail++)); failed+=("$key"); ms="$((ms / 1000)).$((ms % 1000 / 100))s" ;;
  esac
  ((QUIET)) || printf '%-34s %-8s %7s %9s\n' "$name" "$st" "$ms" "$size"
done

if ((fail)); then
  printf '\n%d failed:\n' "$fail"
  for key in "${failed[@]}"; do
    printf '\n--- %s (last lines of %s/%s.log) ---\n' "$key" "$BUILD" "$key"
    tail -n 20 "$BUILD/$key.log" 2>/dev/null
  done
  printf '\n%d ok, %d skipped, %d failed\n' "$ok" "$skip" "$fail"
  exit 1
fi

printf '%d ok, %d skipped (up to date), %d failed\n' "$ok" "$skip" "$fail"
exit 0
