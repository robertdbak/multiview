#!/usr/bin/env bash
# Shared Python discovery helper for `code/packages/*` justfiles.
# Usage: source "$(dirname "$0")/scripts/pick_py.sh"  (or call directly: pick_py.sh <want> [fallback])
# Respects $PYTHON, $VIRTUAL_ENV, relative .venv directories (including workspace/parent .venv), and PATH python3.

pick_py() {
  local want="${1:-numpy}"
  local fallback="${2:-}"
  for req in "$want" "$fallback"; do
    [ -z "$req" ] && continue
    for c in "${PYTHON:-}" "${VIRTUAL_ENV:+$VIRTUAL_ENV/bin/python}" \
             "./.venv/bin/python" "../.venv/bin/python" "../../.venv/bin/python" "../../../.venv/bin/python" \
             "/mnt/Data2/data/research/geomsteer/app/.venv-image/bin/python" \
             "/mnt/Data2/data/research/geomsteer/.venv/bin/python" \
             "$(command -v python3 2>/dev/null || true)" "/usr/bin/python3"; do
      if [ -n "$c" ] && [ -x "$c" ] && "$c" -c "import $req" >/dev/null 2>&1; then
        echo "$c"
        return 0
      fi
    done
  done
  echo "[error] No Python interpreter found with module '$want'. Run 'uv sync --all-packages' in code/packages/." >&2
  return 1
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  pick_py "$@"
fi
