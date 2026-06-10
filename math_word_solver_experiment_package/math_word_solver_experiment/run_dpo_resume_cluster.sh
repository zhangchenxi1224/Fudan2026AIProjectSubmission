#!/usr/bin/env bash
set -euo pipefail

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

MODEL_PATH="${MODEL_PATH:-models/Qwen2.5-0.5B-Instruct}"
SFT_ADAPTER_PATH="${SFT_ADAPTER_PATH:-outputs/cot_sft/final_adapter}"
ACCELERATE_NUM_PROCESSES="${ACCELERATE_NUM_PROCESSES:-1}"
ACCELERATE_MIXED_PRECISION="${ACCELERATE_MIXED_PRECISION:-bf16}"

if [ ! -f "${MODEL_PATH}/model.safetensors" ]; then
  echo "Missing local model at ${MODEL_PATH}" >&2
  exit 1
fi

if [ ! -f "${SFT_ADAPTER_PATH}/adapter_model.safetensors" ]; then
  echo "Missing CoT-SFT adapter at ${SFT_ADAPTER_PATH}" >&2
  exit 1
fi

mkdir -p outputs run_logs

if [ ! -s data/dpo_pairs.jsonl ]; then
  python scripts/build_dpo_data.py --input data/sft_cot_train.jsonl --output data/dpo_pairs.jsonl
fi

python -m accelerate.commands.launch \
  --num_processes "${ACCELERATE_NUM_PROCESSES}" \
  --mixed_precision "${ACCELERATE_MIXED_PRECISION}" \
  scripts/train_dpo_lora.py \
  --config configs/dpo.json \
  --model_name_or_path "${MODEL_PATH}" \
  --train_file data/dpo_pairs.jsonl \
  --output_dir outputs/dpo \
  --sft_adapter_path "${SFT_ADAPTER_PATH}"

python scripts/infer_submit.py \
  --test_file data/valid.json \
  --output_csv run_logs/valid_cot_dpo_sc5.csv \
  --raw_output run_logs/valid_cot_dpo_sc5_raw.jsonl \
  --model_name_or_path "${MODEL_PATH}" \
  --adapter_path outputs/dpo/final_adapter \
  --prompt_mode cot \
  --self_consistency_k 5 \
  --temperature 0.7 \
  --max_new_tokens 192

python scripts/eval_local.py \
  --gold_file data/valid.json \
  --pred_csv run_logs/valid_cot_dpo_sc5.csv \
  --error_csv run_logs/errors_cot_dpo_sc5.csv \
  --metrics_json run_logs/metrics_cot_dpo_sc5.json

python scripts/infer_submit.py \
  --test_file data/test.json \
  --output_csv submit_cot_dpo_sc5.csv \
  --raw_output run_logs/test_cot_dpo_sc5_raw.jsonl \
  --model_name_or_path "${MODEL_PATH}" \
  --adapter_path outputs/dpo/final_adapter \
  --prompt_mode cot \
  --self_consistency_k 5 \
  --temperature 0.7 \
  --max_new_tokens 192

python scripts/summarize_results.py
