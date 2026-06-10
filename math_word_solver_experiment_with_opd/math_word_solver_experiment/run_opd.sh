#!/usr/bin/env bash
set -euo pipefail

# OPD-style On-Policy Preference Distillation for the math-word-solver task.
# Safe usage: rollouts and teacher corrections are built ONLY from train_split.
# Never point --input at data/test.json.

if [ -z "${BASE_MODEL:-}" ] && [ -d "models/Qwen2.5-0.5B-Instruct" ]; then
  BASE_MODEL="models/Qwen2.5-0.5B-Instruct"
else
  BASE_MODEL="${BASE_MODEL:-Qwen/Qwen2.5-0.5B-Instruct}"
fi

TEACHER_ENV_FILE="${TEACHER_ENV_FILE:-.teacher_env}"
if [ -f "${TEACHER_ENV_FILE}" ]; then
  set -a
  # shellcheck disable=SC1090
  . "${TEACHER_ENV_FILE}"
  set +a
fi

START_ADAPTER="${START_ADAPTER:-outputs/cot_sft/final_adapter}"
PROMPT_MODE="${PROMPT_MODE:-cot}"
OPD_SAMPLES="${OPD_SAMPLES:-4}"
OPD_LIMIT="${OPD_LIMIT:-0}"           # set 100 for smoke test; 0 means full train split
OPD_ITER="${OPD_ITER:-1}"             # one iteration is enough for a reportable scheme
TEACHER_MODE="${TEACHER_MODE:-none}"  # none or api
ALLOW_GOLD_FALLBACK="${ALLOW_GOLD_FALLBACK:-1}"
SKIP_FINAL_TEST="${SKIP_FINAL_TEST:-0}"
VALID_LIMIT="${VALID_LIMIT:-0}"

if [ ! -f data/train_split.json ] || [ ! -f data/valid.json ]; then
  echo "[OPD] data/train_split.json or data/valid.json not found; creating a 90/10 split from data/train.json"
  python scripts/check_data.py --train data/train.json --test data/test.json
  python scripts/split_train_valid.py --input data/train.json --train_out data/train_split.json --valid_out data/valid.json --valid_ratio 0.1 --seed 2026
fi

if [ ! -d "${START_ADAPTER}" ]; then
  echo "[OPD] START_ADAPTER=${START_ADAPTER} not found."
  echo "[OPD] First run bash run_answer_sft.sh or bash run_cot_dpo.sh, or set START_ADAPTER=/path/to/adapter."
  exit 1
fi

mkdir -p run_logs data outputs report

VALID_FILE="data/valid.json"
if [ "${VALID_LIMIT}" != "0" ]; then
  VALID_FILE="data/valid_opd_smoke.json"
  python scripts/subset_json.py --input data/valid.json --output "${VALID_FILE}" --limit "${VALID_LIMIT}"
fi

python scripts/infer_submit.py \
  --model_name_or_path "${BASE_MODEL}" \
  --adapter_path "${START_ADAPTER}" \
  --test_file "${VALID_FILE}" \
  --output_csv run_logs/valid_before_opd.csv \
  --raw_output run_logs/valid_before_opd_raw.jsonl \
  --prompt_mode "${PROMPT_MODE}" \
  --self_consistency_k 1 \
  --temperature 0.0 \
  --max_new_tokens 192
python scripts/eval_local.py \
  --gold_file "${VALID_FILE}" \
  --pred_csv run_logs/valid_before_opd.csv \
  --error_csv run_logs/errors_before_opd.csv \
  --metrics_json run_logs/metrics_before_opd.json || true

CURRENT_ADAPTER="${START_ADAPTER}"
for iter in $(seq 1 "${OPD_ITER}"); do
  echo "[OPD] ===== iteration ${iter} / ${OPD_ITER} ====="
  ROLLOUT_FILE="data/opd_rollouts_iter${iter}.jsonl"
  PAIR_FILE="data/opd_pairs_iter${iter}.jsonl"
  STATS_FILE="run_logs/opd_iter${iter}_stats.json"
  OUT_DIR="outputs/opd_dpo_iter${iter}"

  ROLLOUT_ARGS=(
    --input data/train_split.json
    --output "${ROLLOUT_FILE}"
    --model_name_or_path "${BASE_MODEL}"
    --adapter_path "${CURRENT_ADAPTER}"
    --prompt_mode "${PROMPT_MODE}"
    --samples_per_question "${OPD_SAMPLES}"
    --temperature 0.8
    --top_p 0.95
    --max_new_tokens 192
    --resume
  )
  if [ "${OPD_LIMIT}" != "0" ]; then
    ROLLOUT_ARGS+=(--limit "${OPD_LIMIT}")
  fi
  python scripts/build_opd_rollouts.py "${ROLLOUT_ARGS[@]}"

  EXTRA_PAIR_ARGS=()
  if [ "${ALLOW_GOLD_FALLBACK}" = "1" ]; then
    EXTRA_PAIR_ARGS+=(--allow_gold_fallback)
  fi
  python scripts/build_opd_pairs.py \
    --rollouts "${ROLLOUT_FILE}" \
    --output "${PAIR_FILE}" \
    --stats_output "${STATS_FILE}" \
    --teacher_mode "${TEACHER_MODE}" \
    --base_url "${TEACHER_BASE_URL:-}" \
    --api_key_env "${TEACHER_API_KEY_ENV:-TEACHER_API_KEY}" \
    --teacher_model "${TEACHER_MODEL:-}" \
    "${EXTRA_PAIR_ARGS[@]}"

  python -m accelerate.commands.launch scripts/train_opd_dpo_lora.py \
    --config configs/opd_dpo.json \
    --train_file "${PAIR_FILE}" \
    --model_name_or_path "${BASE_MODEL}" \
    --sft_adapter_path "${CURRENT_ADAPTER}" \
    --output_dir "${OUT_DIR}" \
    --gradient_checkpointing

  CURRENT_ADAPTER="${OUT_DIR}/final_adapter"
done

python scripts/infer_submit.py \
  --model_name_or_path "${BASE_MODEL}" \
  --adapter_path "${CURRENT_ADAPTER}" \
  --test_file "${VALID_FILE}" \
  --output_csv "run_logs/valid_opd_iter${OPD_ITER}.csv" \
  --raw_output "run_logs/valid_opd_iter${OPD_ITER}_raw.jsonl" \
  --prompt_mode "${PROMPT_MODE}" \
  --self_consistency_k 5 \
  --temperature 0.7 \
  --max_new_tokens 192
python scripts/eval_local.py \
  --gold_file "${VALID_FILE}" \
  --pred_csv "run_logs/valid_opd_iter${OPD_ITER}.csv" \
  --error_csv "run_logs/errors_opd_iter${OPD_ITER}.csv" \
  --metrics_json "run_logs/metrics_opd_iter${OPD_ITER}.json" || true

if [ "${SKIP_FINAL_TEST}" != "1" ]; then
  python scripts/infer_submit.py \
    --model_name_or_path "${BASE_MODEL}" \
    --adapter_path "${CURRENT_ADAPTER}" \
    --test_file data/test.json \
    --output_csv "submit_opd_iter${OPD_ITER}.csv" \
    --raw_output "run_logs/test_opd_iter${OPD_ITER}_raw.jsonl" \
    --prompt_mode "${PROMPT_MODE}" \
    --self_consistency_k 5 \
    --temperature 0.7 \
    --max_new_tokens 192
fi

python scripts/summarize_opd_experiment.py \
  --stats "run_logs/opd_iter${OPD_ITER}_stats.json" \
  --before_metrics run_logs/metrics_before_opd.json \
  --after_metrics "run_logs/metrics_opd_iter${OPD_ITER}.json" \
  --before_valid_csv run_logs/valid_before_opd.csv \
  --after_valid_csv "run_logs/valid_opd_iter${OPD_ITER}.csv" \
  --output report/OPD_summary.md

echo "[OPD] Done. Final adapter: ${CURRENT_ADAPTER}"
echo "[OPD] Submission: submit_opd_iter${OPD_ITER}.csv"
