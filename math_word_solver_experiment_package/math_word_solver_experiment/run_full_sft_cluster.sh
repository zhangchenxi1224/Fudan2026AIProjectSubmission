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
  echo "Missing AIGW_API_KEY/TEACHER_API_KEY; refusing to build teacher CoT." >&2
  exit 2
fi

MODEL_PATH="${MODEL_PATH:-models/Qwen2.5-0.5B-Instruct}"
ACCELERATE_NUM_PROCESSES="${ACCELERATE_NUM_PROCESSES:-1}"
ACCELERATE_MIXED_PRECISION="${ACCELERATE_MIXED_PRECISION:-bf16}"
TEACHER_BASE_COT="${TEACHER_BASE_COT:-data/train_cot_teacher_real.jsonl}"
FULL_TEACHER_COT="${FULL_TEACHER_COT:-data/train_cot_teacher_real_full.jsonl}"
FULL_TEACHER_MIN_OK="${FULL_TEACHER_MIN_OK:-11999}"
TEACHER_WORKERS="${TEACHER_WORKERS:-4}"
FULL_SFT_OUTPUT_DIR="${FULL_SFT_OUTPUT_DIR:-outputs/cot_sft_real_teacher_full}"

if [ ! -f "${MODEL_PATH}/model.safetensors" ]; then
  echo "Missing local model at ${MODEL_PATH}" >&2
  exit 1
fi

mkdir -p data outputs run_logs

python -m py_compile scripts/*.py
python scripts/check_data.py --train data/train.json --test data/test.json
python scripts/split_train_valid.py --input data/train.json --train_out data/train_split.json --valid_out data/valid.json --valid_ratio 0.1 --seed 2026

python scripts/build_full_teacher_cot.py \
  --input data/train.json \
  --base "${TEACHER_BASE_COT}" \
  --output "${FULL_TEACHER_COT}" \
  --workers "${TEACHER_WORKERS}" \
  --min_ok "${FULL_TEACHER_MIN_OK}"
python scripts/check_teacher_cot.py --input "${FULL_TEACHER_COT}" --min_ok "${FULL_TEACHER_MIN_OK}"
python scripts/build_sft_data.py --input "${FULL_TEACHER_COT}" --output data/sft_cot_train_full.jsonl --mode cot --cot_field solution
python scripts/build_sft_data.py --input data/valid.json --output data/sft_cot_valid.jsonl --mode cot

python -m accelerate.commands.launch \
  --num_processes "${ACCELERATE_NUM_PROCESSES}" \
  --mixed_precision "${ACCELERATE_MIXED_PRECISION}" \
  scripts/train_sft_lora.py \
  --config configs/sft_cot.json \
  --model_name_or_path "${MODEL_PATH}" \
  --train_file data/sft_cot_train_full.jsonl \
  --valid_file data/sft_cot_valid.jsonl \
  --output_dir "${FULL_SFT_OUTPUT_DIR}" \
  --gradient_checkpointing

python scripts/infer_submit.py \
  --test_file data/valid.json \
  --output_csv run_logs/valid_cot_sft_real_teacher_full.csv \
  --raw_output run_logs/valid_cot_sft_real_teacher_full_raw.jsonl \
  --model_name_or_path "${MODEL_PATH}" \
  --adapter_path "${FULL_SFT_OUTPUT_DIR}/final_adapter" \
  --prompt_mode cot \
  --max_new_tokens 192 \
  --flush_every 20
python scripts/eval_local.py \
  --gold_file data/valid.json \
  --pred_csv run_logs/valid_cot_sft_real_teacher_full.csv \
  --error_csv run_logs/errors_cot_sft_real_teacher_full.csv \
  --metrics_json run_logs/metrics_cot_sft_real_teacher_full.json
python scripts/eval_by_type.py \
  --gold_file data/valid.json \
  --pred_csv run_logs/valid_cot_sft_real_teacher_full.csv \
  --baseline_csv run_logs/valid_cot_sft_real_teacher.csv \
  --label cot_sft_real_teacher_full \
  --baseline_label cot_sft_real_teacher \
  --output_json run_logs/by_type_cot_sft_real_teacher_full.json

python scripts/infer_submit.py \
  --test_file data/test.json \
  --output_csv submit_cot_sft_real_teacher_full.csv \
  --raw_output run_logs/test_cot_sft_real_teacher_full_raw.jsonl \
  --model_name_or_path "${MODEL_PATH}" \
  --adapter_path "${FULL_SFT_OUTPUT_DIR}/final_adapter" \
  --prompt_mode cot \
  --max_new_tokens 192 \
  --flush_every 20 \
  --resume
python scripts/check_submit.py --csv submit_cot_sft_real_teacher_full.csv --expected_rows 8000
