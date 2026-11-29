#!/usr/bin/env bash
# Serve `observer-llm` (`MultiObserverLLMEngine` + `ObserverOpenAIServer`) under `llama-swap`.
# `llama-swap` owns the process lifetime and passes `${PORT}` as `$1`.
#
# Usage: llama_swap_observer_serve.sh <port> [extra observer-llm serve flags...]
#
# Environment overrides (optional):
#   OBSERVER_MODEL        HuggingFace repo ID or local snapshot path
#                         (default: Qwen/Qwen3-0.6B)
#   OBSERVER_ALIAS        Primary `llama-swap` model seat alias (default: observer-llm)
#   OBSERVER_BUNDLE_DIR   Directory storing calibrated `<model>_observer.npz` bundles
#   OBSERVER_STANCE_NPZ   Optional pre-calibrated `StanceBank` `.npz` path to mount as `stance`
set -euo pipefail

PORT=${1:?usage: $0 <port> [extra args...]}
shift
EXTRA_ARGS=("$@")

OBS_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PKG_ROOT="$(cd "${OBS_ROOT}/.." && pwd)"
source "${PKG_ROOT}/scripts/pick_py.sh"
VENV_PY="${OBSERVER_PYTHON:-$(pick_py 'numpy,torch,transformers' 'numpy')}"

MODEL="${OBSERVER_MODEL:-Qwen/Qwen3-0.6B}"
ALIAS="${OBSERVER_ALIAS:-observer-llm}"
BUNDLE_DIR="${OBSERVER_BUNDLE_DIR:-${OBS_ROOT}/artifacts}"
SAFE_NAME=$(printf '%s' "$MODEL" | tr '/:' '__')
BUNDLE_PATH="${BUNDLE_DIR}/${SAFE_NAME}_observer.npz"

DEFAULT_STANCE=""
if [[ "$MODEL" == *"Qwen2.5-0.5B-Instruct"* ]]; then
  CAND="/mnt/Data2/data/research/geomsteer/research/data/capture/clean_text_llm/qwen2.5_0.5b_instruct_stance_bank_commercial.npz"
  if [ -f "$CAND" ]; then
    DEFAULT_STANCE="$CAND"
  fi
fi
STANCE_NPZ="${OBSERVER_STANCE_NPZ:-$DEFAULT_STANCE}"

DEFAULT_GLASSES=""
if [[ "$MODEL" == *"Qwen3.5-9B"* ]]; then
  CAND_G="/mnt/Data2/data/rag/verda_h200_official_bench/verda_frontier_123b_106b_72b_70b_9b_glasses.npz"
  if [ -f "$CAND_G" ]; then
    DEFAULT_GLASSES="$CAND_G"
  fi
fi
GLASSES_NPZ="${OBSERVER_GLASSES_NPZ:-$DEFAULT_GLASSES}"
STATEBUS_NPZ="${OBSERVER_STATEBUS_NPZ:-${BUNDLE_DIR}/multi_model_statebus.npz}"

export HF_HOME="${HF_HOME:-/mnt/Data2/second_home/.cache/huggingface}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="${OBS_ROOT}:${PKG_ROOT}/multiobserver:${PKG_ROOT}/statedrive:${PKG_ROOT}/unbundle:${PKG_ROOT}/llm-cartography${PYTHONPATH:+:$PYTHONPATH}"

set -- -m observer_llm.cli serve \
  --host 127.0.0.1 \
  --port "$PORT" \
  --model "$MODEL" \
  --alias "$ALIAS" \
  --bundle "$BUNDLE_PATH" \
  --save-bundle "$BUNDLE_PATH"

if [ -n "$STANCE_NPZ" ] && [ -f "$STANCE_NPZ" ]; then
  set -- "$@" --extra-bundle "stance=${STANCE_NPZ}"
fi
if [ -n "$GLASSES_NPZ" ] && [ -f "$GLASSES_NPZ" ]; then
  set -- "$@" --extra-bundle "frontier_glasses=${GLASSES_NPZ}"
fi
if [ -n "$STATEBUS_NPZ" ] && [ -f "$STATEBUS_NPZ" ]; then
  set -- "$@" --extra-bundle "fleet_statebus=${STATEBUS_NPZ}"
fi

exec "$VENV_PY" "$@" "${EXTRA_ARGS[@]}"
