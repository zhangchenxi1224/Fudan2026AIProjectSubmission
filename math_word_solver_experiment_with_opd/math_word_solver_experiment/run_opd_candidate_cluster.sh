#!/usr/bin/env bash
set -Eeuo pipefail

trap 'rc=$?; echo "[opd-candidate] ERROR rc=${rc} line=${LINENO} cmd=${BASH_COMMAND}" >&2' ERR

VENV="${VENV:-/remote-home1/cxzhang/codex_envs/math_solver_opd_py310}"
BASE_MODEL="${BASE_MODEL:-/remote-home1/cxzhang/codex_models/Qwen2.5-0.5B-Instruct}"
PAIR_FILE="${PAIR_FILE:-data/opd_pairs_iter1.jsonl}"
SFT_ADAPTER="${SFT_ADAPTER:-outputs/sft_answer/final_adapter}"
VALID_FILE="${VALID_FILE:-data/valid.json}"
CANDIDATE_TAG="${CANDIDATE_TAG:?CANDIDATE_TAG is required}"
DPO_CONFIG="${DPO_CONFIG:?DPO_CONFIG is required}"
OUT_DIR="${OUT_DIR:-outputs/${CANDIDATE_TAG}}"
EVAL_TAG="${EVAL_TAG:-${CANDIDATE_TAG}_k1_max128}"
SELF_CONSISTENCY_K="${SELF_CONSISTENCY_K:-1}"
TEMPERATURE="${TEMPERATURE:-0.0}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-128}"

echo "[opd-candidate] host=$(hostname) start=$(date -Is)"
echo "[opd-candidate] candidate=${CANDIDATE_TAG} config=${DPO_CONFIG} out=${OUT_DIR}"

. "${VENV}/bin/activate"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export HF_HOME="${HF_HOME:-/remote-home1/cxzhang/.cache/huggingface}"

test -d "${BASE_MODEL}"
test -d "${SFT_ADAPTER}"
test -s "${PAIR_FILE}"
test -s "${DPO_CONFIG}"

if [ ! -d "${OUT_DIR}/final_adapter" ]; then
  python -m accelerate.commands.launch scripts/train_opd_dpo_lora.py \
    --config "${DPO_CONFIG}" \
    --train_file "${PAIR_FILE}" \
    --model_name_or_path "${BASE_MODEL}" \
    --sft_adapter_path "${SFT_ADAPTER}" \
    --output_dir "${OUT_DIR}" \
    --gradient_checkpointing
else
  echo "[opd-candidate] found existing ${OUT_DIR}/final_adapter; skip training"
fi

python scripts/infer_submit.py \
  --model_name_or_path "${BASE_MODEL}" \
  --adapter_path "${OUT_DIR}/final_adapter" \
  --test_file "${VALID_FILE}" \
  --output_csv "run_logs/valid_${EVAL_TAG}.csv" \
  --raw_output "run_logs/valid_${EVAL_TAG}_raw.jsonl" \
  --prompt_mode answer \
  --self_consistency_k "${SELF_CONSISTENCY_K}" \
  --temperature "${TEMPERATURE}" \
  --max_new_tokens "${MAX_NEW_TOKENS}"

python scripts/eval_local.py \
  --gold_file "${VALID_FILE}" \
  --pred_csv "run_logs/valid_${EVAL_TAG}.csv" \
  --error_csv "run_logs/errors_${EVAL_TAG}.csv" \
  --metrics_json "run_logs/metrics_${EVAL_TAG}.json"

python scripts/summarize_opd_experiment.py \
  --stats run_logs/opd_iter1_stats.json \
  --before_metrics run_logs/metrics_before_opd.json \
  --after_metrics "run_logs/metrics_${EVAL_TAG}.json" \
  --before_valid_csv run_logs/valid_before_opd.csv \
  --after_valid_csv "run_logs/valid_${EVAL_TAG}.csv" \
  --output "report/${EVAL_TAG}_summary.md"

echo "[opd-candidate] done=$(date -Is)"
