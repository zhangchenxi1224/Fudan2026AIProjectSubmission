#!/usr/bin/env bash
set -euo pipefail

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

MODEL_PATH="${MODEL_PATH:-models/Qwen2.5-0.5B-Instruct}"
DPO_OUTPUT_DIR="${DPO_OUTPUT_DIR:-outputs/dpo_real_teacher}"

if [ ! -f "${MODEL_PATH}/model.safetensors" ]; then
  echo "Missing local model at ${MODEL_PATH}" >&2
  exit 1
fi
if [ ! -d "${DPO_OUTPUT_DIR}/final_adapter" ]; then
  echo "Missing DPO adapter at ${DPO_OUTPUT_DIR}/final_adapter" >&2
  exit 1
fi

mkdir -p run_logs

python -m py_compile scripts/answer_normalizer.py scripts/infer_submit.py
PYTHONPATH=scripts python - <<'PY'
from answer_normalizer import canonical_string
print("normalizer_check", canonical_string("Infinity"))
PY

python scripts/infer_submit.py \
  --test_file data/valid.json \
  --output_csv run_logs/valid_cot_dpo_sc5_real_teacher.csv \
  --raw_output run_logs/valid_cot_dpo_sc5_real_teacher_raw.jsonl \
  --model_name_or_path "${MODEL_PATH}" \
  --adapter_path "${DPO_OUTPUT_DIR}/final_adapter" \
  --prompt_mode cot \
  --self_consistency_k 5 \
  --temperature 0.7 \
  --max_new_tokens 192 \
  --resume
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
  --max_new_tokens 192 \
  --resume

python scripts/summarize_results.py
