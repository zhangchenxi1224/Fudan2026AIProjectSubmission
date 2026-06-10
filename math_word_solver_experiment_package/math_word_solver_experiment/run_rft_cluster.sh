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
  echo "Missing AIGW_API_KEY/TEACHER_API_KEY; refusing teacher augmentation." >&2
  exit 2
fi

MODEL_PATH="${MODEL_PATH:-models/Qwen2.5-0.5B-Instruct}"
BEST_SFT_OUTPUT_DIR="${BEST_SFT_OUTPUT_DIR:-outputs/cot_sft_real_teacher}"
RFT_OUTPUT_DIR="${RFT_OUTPUT_DIR:-outputs/cot_sft_rft_v1}"
ACCELERATE_NUM_PROCESSES="${ACCELERATE_NUM_PROCESSES:-1}"
ACCELERATE_MIXED_PRECISION="${ACCELERATE_MIXED_PRECISION:-bf16}"
RFT_VALID_GATE="${RFT_VALID_GATE:-0.618}"
WEAK_AUG_MAX_ROWS="${WEAK_AUG_MAX_ROWS:-4000}"

if [ ! -f "${MODEL_PATH}/model.safetensors" ]; then
  echo "Missing local model at ${MODEL_PATH}" >&2
  exit 1
fi
if [ ! -d "${BEST_SFT_OUTPUT_DIR}/final_adapter" ]; then
  echo "Missing best SFT adapter at ${BEST_SFT_OUTPUT_DIR}/final_adapter" >&2
  exit 1
fi

mkdir -p data outputs run_logs
python -m py_compile scripts/*.py
python scripts/check_data.py --train data/train.json --test data/test.json
python scripts/split_train_valid.py --input data/train.json --train_out data/train_split.json --valid_out data/valid.json --valid_ratio 0.1 --seed 2026

python scripts/infer_submit.py \
  --test_file data/train_split.json \
  --output_csv run_logs/train_split_cot_sft_real_teacher_sample_k3.csv \
  --raw_output run_logs/train_split_cot_sft_real_teacher_sample_k3_raw.jsonl \
  --model_name_or_path "${MODEL_PATH}" \
  --adapter_path "${BEST_SFT_OUTPUT_DIR}/final_adapter" \
  --prompt_mode cot \
  --self_consistency_k 3 \
  --temperature 0.7 \
  --max_new_tokens 192 \
  --flush_every 5 \
  --resume

python scripts/select_weak_examples.py \
  --input data/train_split.json \
  --output data/train_weak_targets.json \
  --max_rows "${WEAK_AUG_MAX_ROWS}"
python scripts/augment_with_teacher.py \
  --input data/train_weak_targets.json \
  --output data/train_teacher_aug_weak.jsonl \
  --n_per_problem 1 \
  --limit "${WEAK_AUG_MAX_ROWS}" \
  --temperature 0.7

python scripts/build_rft_sft_data.py \
  --teacher_cot data/train_cot_teacher_real.jsonl \
  --gold_file data/train_split.json \
  --raw_file run_logs/train_split_cot_sft_real_teacher_sample_k3_raw.jsonl \
  --augmentation_file data/train_teacher_aug_weak.jsonl \
  --output data/sft_cot_rft_train.jsonl \
  --max_rft_rows 10800 \
  --max_rft_per_problem 1 \
  --max_aug_rows "${WEAK_AUG_MAX_ROWS}" \
  --require_teacher_ok
python scripts/build_sft_data.py --input data/valid.json --output data/sft_cot_valid.jsonl --mode cot

python -m accelerate.commands.launch \
  --num_processes "${ACCELERATE_NUM_PROCESSES}" \
  --mixed_precision "${ACCELERATE_MIXED_PRECISION}" \
  scripts/train_sft_lora.py \
  --config configs/sft_cot_rft.json \
  --model_name_or_path "${MODEL_PATH}" \
  --train_file data/sft_cot_rft_train.jsonl \
  --valid_file data/sft_cot_valid.jsonl \
  --output_dir "${RFT_OUTPUT_DIR}" \
  --gradient_checkpointing

python scripts/infer_submit.py \
  --test_file data/valid.json \
  --output_csv run_logs/valid_cot_sft_rft_v1.csv \
  --raw_output run_logs/valid_cot_sft_rft_v1_raw.jsonl \
  --model_name_or_path "${MODEL_PATH}" \
  --adapter_path "${RFT_OUTPUT_DIR}/final_adapter" \
  --prompt_mode cot \
  --max_new_tokens 192 \
  --flush_every 20
python scripts/eval_local.py \
  --gold_file data/valid.json \
  --pred_csv run_logs/valid_cot_sft_rft_v1.csv \
  --error_csv run_logs/errors_cot_sft_rft_v1.csv \
  --metrics_json run_logs/metrics_cot_sft_rft_v1.json
python scripts/eval_by_type.py \
  --gold_file data/valid.json \
  --pred_csv run_logs/valid_cot_sft_rft_v1.csv \
  --baseline_csv run_logs/valid_cot_sft_real_teacher.csv \
  --label cot_sft_rft_v1 \
  --baseline_label cot_sft_real_teacher \
  --output_json run_logs/by_type_cot_sft_rft_v1.json

RFT_ACC="$(python - <<'PY'
import json
print(json.load(open("run_logs/metrics_cot_sft_rft_v1.json", encoding="utf-8"))["accuracy"])
PY
)"
echo "RFT_ACC=${RFT_ACC}"
RUN_TEST="$(python - <<PY
acc=float("${RFT_ACC}")
print("1" if acc >= float("${RFT_VALID_GATE}") else "0")
PY
)"
if [ "${RUN_TEST}" != "1" ]; then
  echo "RFT gate failed; not running test inference."
  exit 0
fi

python scripts/infer_submit.py \
  --test_file data/test.json \
  --output_csv submit_cot_sft_rft_v1.csv \
  --raw_output run_logs/test_cot_sft_rft_v1_raw.jsonl \
  --model_name_or_path "${MODEL_PATH}" \
  --adapter_path "${RFT_OUTPUT_DIR}/final_adapter" \
  --prompt_mode cot \
  --max_new_tokens 192 \
  --flush_every 20 \
  --resume
python scripts/check_submit.py --csv submit_cot_sft_rft_v1.csv --expected_rows 8000

python scripts/infer_submit.py \
  --test_file data/valid.json \
  --output_csv run_logs/valid_cot_sft_rft_v1_sc5.csv \
  --raw_output run_logs/valid_cot_sft_rft_v1_sc5_raw.jsonl \
  --model_name_or_path "${MODEL_PATH}" \
  --adapter_path "${RFT_OUTPUT_DIR}/final_adapter" \
  --prompt_mode cot \
  --self_consistency_k 5 \
  --temperature 0.7 \
  --max_new_tokens 192 \
  --flush_every 5 \
  --resume
python scripts/eval_local.py \
  --gold_file data/valid.json \
  --pred_csv run_logs/valid_cot_sft_rft_v1_sc5.csv \
  --error_csv run_logs/errors_cot_sft_rft_v1_sc5.csv \
  --metrics_json run_logs/metrics_cot_sft_rft_v1_sc5.json
