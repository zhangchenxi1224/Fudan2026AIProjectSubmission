#!/usr/bin/env bash
set -Eeuo pipefail

trap 'rc=$?; echo "[eval-opd] ERROR rc=${rc} line=${LINENO} cmd=${BASH_COMMAND}" >&2' ERR

VENV="${VENV:-/remote-home1/cxzhang/codex_envs/math_solver_opd_py310}"
BASE_MODEL="${BASE_MODEL:-/remote-home1/cxzhang/codex_models/Qwen2.5-0.5B-Instruct}"
OUT_DIR="${OUT_DIR:-outputs/opd_dpo_iter1}"
VALID_FILE="${VALID_FILE:-data/valid.json}"
SELF_CONSISTENCY_K="${SELF_CONSISTENCY_K:-5}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-32}"

echo "[eval-opd] host=$(hostname) start=$(date -Is)"
echo "[eval-opd] base_model=${BASE_MODEL}"
echo "[eval-opd] adapter=${OUT_DIR}/final_adapter k=${SELF_CONSISTENCY_K} max_new_tokens=${MAX_NEW_TOKENS}"

. "${VENV}/bin/activate"

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export HF_HOME="${HF_HOME:-/remote-home1/cxzhang/.cache/huggingface}"

test -d "${BASE_MODEL}"
test -d "${OUT_DIR}/final_adapter"
test -s "${VALID_FILE}"

python -c "from trl import DPOConfig, DPOTrainer; import trl, transformers, torch, peft; print('[eval-opd] deps', trl.__version__, transformers.__version__, torch.__version__, peft.__version__)"

python scripts/infer_submit.py \
  --model_name_or_path "${BASE_MODEL}" \
  --adapter_path "${OUT_DIR}/final_adapter" \
  --test_file "${VALID_FILE}" \
  --output_csv run_logs/valid_opd_iter1.csv \
  --raw_output run_logs/valid_opd_iter1_raw.jsonl \
  --prompt_mode answer \
  --self_consistency_k "${SELF_CONSISTENCY_K}" \
  --temperature 0.7 \
  --max_new_tokens "${MAX_NEW_TOKENS}"

python scripts/eval_local.py \
  --gold_file "${VALID_FILE}" \
  --pred_csv run_logs/valid_opd_iter1.csv \
  --error_csv run_logs/errors_opd_iter1.csv \
  --metrics_json run_logs/metrics_opd_iter1.json

python scripts/summarize_opd_experiment.py \
  --stats run_logs/opd_iter1_stats.json \
  --before_metrics run_logs/metrics_before_opd.json \
  --after_metrics run_logs/metrics_opd_iter1.json \
  --before_valid_csv run_logs/valid_before_opd.csv \
  --after_valid_csv run_logs/valid_opd_iter1.csv \
  --output report/OPD_summary.md

echo "[eval-opd] done=$(date -Is)"
