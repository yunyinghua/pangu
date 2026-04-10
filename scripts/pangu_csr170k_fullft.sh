#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

USE_SETUP="${USE_SETUP:-0}"
if [ "${USE_SETUP}" = "1" ] && [ -f "${PROJECT_DIR}/scripts/setup/setup.sh" ]; then
  source "${PROJECT_DIR}/scripts/setup/setup.sh"
fi

export PYTHONPATH="${PROJECT_DIR}:${PYTHONPATH:-}"
export HF_HOME="${HF_HOME:-${PROJECT_DIR}/.hf}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-0}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-0}"

ulimit -c unlimited

DEFAULT_MODEL_PATH="${PROJECT_DIR}/../models/openpangu-embedded-7b-model"
MODEL="${1:-${MODEL:-${DEFAULT_MODEL_PATH}}}"

if [ "$#" -ge 2 ]; then
  shift 2
else
  shift "$#"
fi

SEED=42
today=$(date +%m%d)
CHECKPOINT_PATH="${PROJECT_DIR}/checkpoints/pangu/csr170k/${today}_fullft"
LOG_FILE="${PROJECT_DIR}/log/train/pangu/csr170k/${today}_fullft_linearonly_lr2e-6.txt"

mkdir -p "$(dirname "${CHECKPOINT_PATH}")" "$(dirname "${LOG_FILE}")"

cd "${PROJECT_DIR}"

export ASCEND_RT_VISIBLE_DEVICES=0

python -m spft.train.main \
    --report_to none \
    --output_dir "${CHECKPOINT_PATH}" \
    --seed "${SEED}" \
    --model_name_or_path "${MODEL}" \
    --config "${PROJECT_DIR}/configs/train/csr170k_fullft.yaml" \
    --trust_remote_code True \
    "$@" \
    > "${LOG_FILE}" 2>&1 &
