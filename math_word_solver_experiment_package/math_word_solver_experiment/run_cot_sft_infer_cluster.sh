#!/usr/bin/env bash
set -euo pipefail

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

MODEL_PATH="${MODEL_PATH:-models/Qwen2.5-0.5B-Instruct}"
ADAPTER_PATH="${ADAPTER_PATH:-outputs/cot_sft/final_adapter}"

if [ ! -f "${MODEL_PATH}/model.safetensors" ]; then
  echo "Missing local model at ${MODEL_PATH}" >&2
  exit 1
fi

if [ ! -f "${ADAPTER_PATH}/adapter_model.safetensors" ]; then
  echo "Missing CoT-SFT adapter at ${ADAPTER_PATH}" >&2
  exit 1
fi

mkdir -p run_logs

python scripts/infer_submit.py \
  --model_name_or_path "${MODEL_PATH}" \
  --test_file data/valid.json \
  --output_csv run_logs/valid_cot_sft.csv \
  --raw_output run_logs/valid_cot_sft_raw.jsonl \
  --adapter_path "${ADAPTER_PATH}" \
  --prompt_mode cot \
  --max_new_tokens 192

python scripts/eval_local.py \
  --gold_file data/valid.json \
  --pred_csv run_logs/valid_cot_sft.csv \
  --error_csv run_logs/errors_cot_sft.csv \
  --metrics_json run_logs/metrics_cot_sft.json

python scripts/infer_submit.py \
  --model_name_or_path "${MODEL_PATH}" \
  --test_file data/test.json \
  --output_csv submit_cot_sft.csv \
  --raw_output run_logs/test_cot_sft_raw.jsonl \
  --adapter_path "${ADAPTER_PATH}" \
  --prompt_mode cot \
  --max_new_tokens 192

python scripts/summarize_results.py
