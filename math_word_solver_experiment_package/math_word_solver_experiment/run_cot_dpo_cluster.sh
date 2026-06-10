#!/usr/bin/env bash
set -euo pipefail

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

TEACHER_SECRET_ENV="${TEACHER_SECRET_ENV:-$HOME/.codex_secrets/aigw_teacher.env}"
if [ -f "$TEACHER_SECRET_ENV" ]; then
  set -a
  # shellcheck disable=SC1090
  . "$TEACHER_SECRET_ENV"
  set +a
fi
export TEACHER_BASE_URL="${TEACHER_BASE_URL:-https://aigw.sotatts.online/v1}"
export TEACHER_MODEL="${TEACHER_MODEL:-gpt-5.4}"
export TEACHER_API_KEY_ENV="${TEACHER_API_KEY_ENV:-AIGW_API_KEY}"

if [ -z "${AIGW_API_KEY:-}" ] && [ -z "${TEACHER_API_KEY:-}" ]; then
  echo "Missing AIGW_API_KEY/TEACHER_API_KEY; refusing to build fallback CoT." >&2
  exit 2
fi

MODEL_PATH="${MODEL_PATH:-models/Qwen2.5-0.5B-Instruct}"
ACCELERATE_NUM_PROCESSES="${ACCELERATE_NUM_PROCESSES:-1}"
ACCELERATE_MIXED_PRECISION="${ACCELERATE_MIXED_PRECISION:-bf16}"
TEACHER_COT_FILE="${TEACHER_COT_FILE:-data/train_cot_teacher_real.jsonl}"
TEACHER_WORKERS="${TEACHER_WORKERS:-4}"
TEACHER_MIN_OK="${TEACHER_MIN_OK:-10800}"
COT_SFT_OUTPUT_DIR="${COT_SFT_OUTPUT_DIR:-outputs/cot_sft_real_teacher}"
DPO_OUTPUT_DIR="${DPO_OUTPUT_DIR:-outputs/dpo_real_teacher}"

if [ ! -f "${MODEL_PATH}/model.safetensors" ]; then
  echo "Missing local model at ${MODEL_PATH}" >&2
  exit 1
fi

mkdir -p outputs run_logs

python scripts/check_data.py --train data/train.json --test data/test.json
python scripts/split_train_valid.py --input data/train.json --train_out data/train_split.json --valid_out data/valid.json --valid_ratio 0.1 --seed 2026

python scripts/build_cot_with_teacher_parallel.py \
  --input data/train_split.json \
  --output "${TEACHER_COT_FILE}" \
  --workers "${TEACHER_WORKERS}"
python scripts/check_teacher_cot.py --input "${TEACHER_COT_FILE}" --min_ok "${TEACHER_MIN_OK}"
python scripts/build_sft_data.py --input "${TEACHER_COT_FILE}" --output data/sft_cot_train.jsonl --mode cot --cot_field solution
python scripts/build_sft_data.py --input data/valid.json --output data/sft_cot_valid.jsonl --mode cot

python -m accelerate.commands.launch \
  --num_processes "${ACCELERATE_NUM_PROCESSES}" \
  --mixed_precision "${ACCELERATE_MIXED_PRECISION}" \
  scripts/train_sft_lora.py \
  --config configs/sft_cot.json \
  --model_name_or_path "${MODEL_PATH}" \
  --train_file data/sft_cot_train.jsonl \
  --valid_file data/sft_cot_valid.jsonl \
  --output_dir "${COT_SFT_OUTPUT_DIR}" \
  --gradient_checkpointing

python scripts/infer_submit.py \
  --test_file data/valid.json \
  --output_csv run_logs/valid_cot_sft_real_teacher.csv \
  --raw_output run_logs/valid_cot_sft_real_teacher_raw.jsonl \
  --model_name_or_path "${MODEL_PATH}" \
  --adapter_path "${COT_SFT_OUTPUT_DIR}/final_adapter" \
  --prompt_mode cot \
  --max_new_tokens 192
python scripts/eval_local.py \
  --gold_file data/valid.json \
  --pred_csv run_logs/valid_cot_sft_real_teacher.csv \
  --error_csv run_logs/errors_cot_sft_real_teacher.csv \
  --metrics_json run_logs/metrics_cot_sft_real_teacher.json

python scripts/infer_submit.py \
  --test_file data/test.json \
  --output_csv submit_cot_sft_real_teacher.csv \
  --raw_output run_logs/test_cot_sft_real_teacher_raw.jsonl \
  --model_name_or_path "${MODEL_PATH}" \
  --adapter_path "${COT_SFT_OUTPUT_DIR}/final_adapter" \
  --prompt_mode cot \
  --max_new_tokens 192

python scripts/build_dpo_data.py --input data/sft_cot_train.jsonl --output data/dpo_pairs.jsonl
python -m accelerate.commands.launch \
  --num_processes "${ACCELERATE_NUM_PROCESSES}" \
  --mixed_precision "${ACCELERATE_MIXED_PRECISION}" \
  scripts/train_dpo_lora.py \
  --config configs/dpo.json \
  --model_name_or_path "${MODEL_PATH}" \
  --train_file data/dpo_pairs.jsonl \
  --output_dir "${DPO_OUTPUT_DIR}" \
  --sft_adapter_path "${COT_SFT_OUTPUT_DIR}/final_adapter"

python scripts/infer_submit.py \
  --test_file data/valid.json \
  --output_csv run_logs/valid_cot_dpo_sc5_real_teacher.csv \
  --raw_output run_logs/valid_cot_dpo_sc5_real_teacher_raw.jsonl \
  --model_name_or_path "${MODEL_PATH}" \
  --adapter_path "${DPO_OUTPUT_DIR}/final_adapter" \
  --prompt_mode cot \
  --self_consistency_k 5 \
  --temperature 0.7 \
  --max_new_tokens 192
python scripts/eval_local.py \
  --gold_file data/valid.json \
  --pred_csv run_logs/valid_cot_dpo_sc5_real_teacher.csv \
  --error_csv run_logs/errors_cot_dpo_sc5_real_teacher.csv \
  --metrics_json run_logs/metrics_cot_dpo_sc5_real_teacher.json

python scripts/infer_submit.py \
  --test_file data/test.json \
  --output_csv submit_cot_dpo_sc5_real_teacher.csv \
  --raw_output run_logs/test_cot_dpo_sc5_real_teacher_raw.jsonl \
  --model_name_or_path "${MODEL_PATH}" \
  --adapter_path "${DPO_OUTPUT_DIR}/final_adapter" \
  --prompt_mode cot \
  --self_consistency_k 5 \
  --temperature 0.7 \
  --max_new_tokens 192
python scripts/summarize_results.py
