#!/usr/bin/env bash
set -Eeuo pipefail

trap 'rc=$?; echo "[resume-opd] ERROR rc=${rc} line=${LINENO} cmd=${BASH_COMMAND}" >&2' ERR

VENV="${VENV:-/remote-home1/cxzhang/codex_envs/math_solver_opd_py310}"
BASE_MODEL="${BASE_MODEL:-/remote-home1/cxzhang/codex_models/Qwen2.5-0.5B-Instruct}"
PAIRS_FILE="${PAIRS_FILE:-data/opd_pairs_iter1.jsonl}"
SFT_ADAPTER="${SFT_ADAPTER:-outputs/sft_answer/final_adapter}"
OUT_DIR="${OUT_DIR:-outputs/opd_dpo_iter1}"
VALID_FILE="${VALID_FILE:-data/valid.json}"
SELF_CONSISTENCY_K="${SELF_CONSISTENCY_K:-5}"

echo "[resume-opd] host=$(hostname) start=$(date -Is)"
echo "[resume-opd] base_model=${BASE_MODEL}"
echo "[resume-opd] pairs=${PAIRS_FILE}"
echo "[resume-opd] sft_adapter=${SFT_ADAPTER}"

. "${VENV}/bin/activate"

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export HF_HOME="${HF_HOME:-/remote-home1/cxzhang/.cache/huggingface}"

test -s "${PAIRS_FILE}"
test -d "${SFT_ADAPTER}"
test -d "${BASE_MODEL}"

python -c "from trl import DPOConfig, DPOTrainer; import trl, transformers, torch, peft; print('[resume-opd] deps', trl.__version__, transformers.__version__, torch.__version__, peft.__version__)"

echo "[resume-opd] training OPD-DPO"
python -m accelerate.commands.launch scripts/train_opd_dpo_lora.py \
  --config configs/opd_dpo.json \
  --train_file "${PAIRS_FILE}" \
  --model_name_or_path "${BASE_MODEL}" \
  --sft_adapter_path "${SFT_ADAPTER}" \
  --output_dir "${OUT_DIR}" \
  --gradient_checkpointing

echo "[resume-opd] evaluating OPD adapter on validation split"
python scripts/infer_submit.py \
  --model_name_or_path "${BASE_MODEL}" \
  --adapter_path "${OUT_DIR}/final_adapter" \
  --test_file "${VALID_FILE}" \
  --output_csv run_logs/valid_opd_iter1.csv \
  --raw_output run_logs/valid_opd_iter1_raw.jsonl \
  --prompt_mode answer \
  --self_consistency_k "${SELF_CONSISTENCY_K}" \
  --temperature 0.7 \
  --max_new_tokens 192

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

echo "[resume-opd] done=$(date -Is)"
