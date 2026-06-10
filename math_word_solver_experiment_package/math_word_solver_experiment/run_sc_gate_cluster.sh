#!/usr/bin/env bash
set -euo pipefail

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

MODEL_PATH="${MODEL_PATH:-models/Qwen2.5-0.5B-Instruct}"
BEST_SFT_OUTPUT_DIR="${BEST_SFT_OUTPUT_DIR:-outputs/cot_sft_real_teacher}"
FULL_SFT_OUTPUT_DIR="${FULL_SFT_OUTPUT_DIR:-outputs/cot_sft_real_teacher_full}"
SC5_GATE_MIN="${SC5_GATE_MIN:-0.613}"
SC5_GATE_LOW="${SC5_GATE_LOW:-0.608}"
SC10_GATE_MIN="${SC10_GATE_MIN:-0.613}"

if [ ! -f "${MODEL_PATH}/model.safetensors" ]; then
  echo "Missing local model at ${MODEL_PATH}" >&2
  exit 1
fi
if [ ! -d "${BEST_SFT_OUTPUT_DIR}/final_adapter" ]; then
  echo "Missing best SFT adapter at ${BEST_SFT_OUTPUT_DIR}/final_adapter" >&2
  exit 1
fi

mkdir -p run_logs
python -m py_compile scripts/*.py

python scripts/infer_submit.py \
  --test_file data/valid.json \
  --output_csv run_logs/valid_cot_sft_real_teacher_sc5.csv \
  --raw_output run_logs/valid_cot_sft_real_teacher_sc5_raw.jsonl \
  --model_name_or_path "${MODEL_PATH}" \
  --adapter_path "${BEST_SFT_OUTPUT_DIR}/final_adapter" \
  --prompt_mode cot \
  --self_consistency_k 5 \
  --temperature 0.7 \
  --max_new_tokens 192 \
  --flush_every 5 \
  --resume
python scripts/eval_local.py \
  --gold_file data/valid.json \
  --pred_csv run_logs/valid_cot_sft_real_teacher_sc5.csv \
  --error_csv run_logs/errors_cot_sft_real_teacher_sc5.csv \
  --metrics_json run_logs/metrics_cot_sft_real_teacher_sc5.json
python scripts/eval_by_type.py \
  --gold_file data/valid.json \
  --pred_csv run_logs/valid_cot_sft_real_teacher_sc5.csv \
  --baseline_csv run_logs/valid_cot_sft_real_teacher.csv \
  --label cot_sft_real_teacher_sc5 \
  --baseline_label cot_sft_real_teacher \
  --output_json run_logs/by_type_cot_sft_real_teacher_sc5.json

SC5_ACC="$(python - <<'PY'
import json
print(json.load(open("run_logs/metrics_cot_sft_real_teacher_sc5.json", encoding="utf-8"))["accuracy"])
PY
)"
echo "SC5_ACC=${SC5_ACC}"

RUN_TEST_SC5="$(python - <<PY
acc=float("${SC5_ACC}")
print("1" if acc >= float("${SC5_GATE_MIN}") else "0")
PY
)"
RUN_SC10="$(python - <<PY
acc=float("${SC5_ACC}")
print("1" if float("${SC5_GATE_LOW}") <= acc < float("${SC5_GATE_MIN}") else "0")
PY
)"

if [ "${RUN_SC10}" = "1" ]; then
  python scripts/infer_submit.py \
    --test_file data/valid.json \
    --output_csv run_logs/valid_cot_sft_real_teacher_sc10.csv \
    --raw_output run_logs/valid_cot_sft_real_teacher_sc10_raw.jsonl \
    --model_name_or_path "${MODEL_PATH}" \
    --adapter_path "${BEST_SFT_OUTPUT_DIR}/final_adapter" \
    --prompt_mode cot \
    --self_consistency_k 10 \
    --temperature 0.7 \
    --max_new_tokens 192 \
    --flush_every 5 \
    --resume
  python scripts/eval_local.py \
    --gold_file data/valid.json \
    --pred_csv run_logs/valid_cot_sft_real_teacher_sc10.csv \
    --error_csv run_logs/errors_cot_sft_real_teacher_sc10.csv \
    --metrics_json run_logs/metrics_cot_sft_real_teacher_sc10.json
  python scripts/eval_by_type.py \
    --gold_file data/valid.json \
    --pred_csv run_logs/valid_cot_sft_real_teacher_sc10.csv \
    --baseline_csv run_logs/valid_cot_sft_real_teacher.csv \
    --label cot_sft_real_teacher_sc10 \
    --baseline_label cot_sft_real_teacher \
    --output_json run_logs/by_type_cot_sft_real_teacher_sc10.json
  SC10_ACC="$(python - <<'PY'
import json
print(json.load(open("run_logs/metrics_cot_sft_real_teacher_sc10.json", encoding="utf-8"))["accuracy"])
PY
)"
  echo "SC10_ACC=${SC10_ACC}"
  RUN_TEST_SC5="$(python - <<PY
acc=float("${SC10_ACC}")
print("1" if acc >= float("${SC10_GATE_MIN}") else "0")
PY
)"
fi

if [ "${RUN_TEST_SC5}" != "1" ]; then
  echo "SC gate failed; not running expensive full-adapter test SC."
  exit 0
fi
if [ ! -d "${FULL_SFT_OUTPUT_DIR}/final_adapter" ]; then
  echo "SC gate passed, but full adapter is not ready yet: ${FULL_SFT_OUTPUT_DIR}/final_adapter"
  exit 0
fi

python scripts/infer_submit.py \
  --test_file data/test.json \
  --output_csv submit_cot_sft_real_teacher_full_sc5.csv \
  --raw_output run_logs/test_cot_sft_real_teacher_full_sc5_raw.jsonl \
  --model_name_or_path "${MODEL_PATH}" \
  --adapter_path "${FULL_SFT_OUTPUT_DIR}/final_adapter" \
  --prompt_mode cot \
  --self_consistency_k 5 \
  --temperature 0.7 \
  --max_new_tokens 192 \
  --flush_every 5 \
  --resume
python scripts/check_submit.py --csv submit_cot_sft_real_teacher_full_sc5.csv --expected_rows 8000
