#!/usr/bin/env bash
set -Eeuo pipefail

trap 'rc=$?; echo "[opd-v2] ERROR rc=${rc} line=${LINENO} cmd=${BASH_COMMAND}" >&2' ERR

echo "[opd-v2] host=$(hostname) start=$(date -Is)"

VENV="${VENV:-/remote-home1/cxzhang/codex_envs/math_solver_opd_py310}"
if [ -f "${VENV}/bin/activate" ]; then
  # shellcheck disable=SC1090
  . "${VENV}/bin/activate"
fi

if [ -z "${BASE_MODEL:-}" ] && [ -d "/remote-home1/cxzhang/codex_models/Qwen2.5-0.5B-Instruct" ]; then
  BASE_MODEL="/remote-home1/cxzhang/codex_models/Qwen2.5-0.5B-Instruct"
elif [ -z "${BASE_MODEL:-}" ] && [ -d "models/Qwen2.5-0.5B-Instruct" ]; then
  BASE_MODEL="models/Qwen2.5-0.5B-Instruct"
else
  BASE_MODEL="${BASE_MODEL:-Qwen/Qwen2.5-0.5B-Instruct}"
fi

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export HF_HOME="${HF_HOME:-/remote-home1/cxzhang/.cache/huggingface}"

START_ADAPTER="${START_ADAPTER:-outputs/sft_answer/final_adapter}"
ROLLOUT_FILE="${ROLLOUT_FILE:-data/opd_rollouts_iter1.jsonl}"
TEACHER_PAIRS="${TEACHER_PAIRS:-data/opd_pairs_iter1.jsonl}"
VALID_FILE="${VALID_FILE:-data/valid.json}"
GATE_FILE="${GATE_FILE:-data/valid_gate_300.json}"
TEST_FILE="${TEST_FILE:-data/test.json}"
OPD_LIMIT="${OPD_LIMIT:-0}"
DIRTY_THRESHOLD="${DIRTY_THRESHOLD:-0.10}"
GATE_MARGIN="${GATE_MARGIN:-0.02}"
RUN_ITER2="${RUN_ITER2:-auto}"
ITER2_LIMIT="${ITER2_LIMIT:-0}"
SKIP_FINAL_TEST="${SKIP_FINAL_TEST:-0}"

mkdir -p data outputs run_logs report

if [ ! -f data/train_split.json ] || [ ! -f "${VALID_FILE}" ]; then
  echo "[opd-v2] creating train/valid split"
  python scripts/check_data.py --train data/train.json --test data/test.json
  python scripts/split_train_valid.py --input data/train.json --train_out data/train_split.json --valid_out data/valid.json --valid_ratio 0.1 --seed 2026
fi

if [ ! -d "${START_ADAPTER}" ]; then
  echo "[opd-v2] missing START_ADAPTER=${START_ADAPTER}; run answer SFT first." >&2
  exit 1
fi

if [ ! -f data/sft_answer_train.jsonl ]; then
  python scripts/build_sft_data.py --input data/train_split.json --output data/sft_answer_train.jsonl --mode answer
fi

if [ ! -f "${GATE_FILE}" ]; then
  python scripts/subset_json.py --input "${VALID_FILE}" --output "${GATE_FILE}" --limit 300
fi

eval_adapter() {
  local adapter="$1"
  local split_file="$2"
  local tag="$3"
  local max_new_tokens="${4:-32}"
  python scripts/infer_submit.py \
    --model_name_or_path "${BASE_MODEL}" \
    --adapter_path "${adapter}" \
    --test_file "${split_file}" \
    --output_csv "run_logs/valid_${tag}.csv" \
    --raw_output "run_logs/valid_${tag}_raw.jsonl" \
    --prompt_mode answer \
    --self_consistency_k 1 \
    --temperature 0.0 \
    --max_new_tokens "${max_new_tokens}" \
    --answer_extraction_policy first_line
  python scripts/eval_local.py \
    --gold_file "${split_file}" \
    --pred_csv "run_logs/valid_${tag}.csv" \
    --error_csv "run_logs/errors_${tag}.csv" \
    --metrics_json "run_logs/metrics_${tag}.json"
  python scripts/analyze_opd_v2_outputs.py \
    --raw_output "run_logs/valid_${tag}_raw.jsonl" \
    --metrics_json "run_logs/metrics_${tag}.json" \
    --output "run_logs/quality_${tag}.json"
}

json_value() {
  local file="$1"
  local expr="$2"
  python - "$file" "$expr" <<'PY'
import json, sys
path, expr = sys.argv[1], sys.argv[2]
with open(path, "r", encoding="utf-8") as f:
    obj = json.load(f)
cur = obj
for part in expr.split("."):
    cur = cur[part]
print(cur)
PY
}

float_compare() {
  python - "$1" "$2" "$3" <<'PY'
import sys
a, op, b = float(sys.argv[1]), sys.argv[2], float(sys.argv[3])
ok = {
    ">": a > b,
    ">=": a >= b,
    "<": a < b,
    "<=": a <= b,
}[op]
print("1" if ok else "0")
PY
}

if [ ! -f run_logs/metrics_sft_gate.json ]; then
  echo "[opd-v2] evaluating SFT gate baseline"
  eval_adapter "${START_ADAPTER}" "${GATE_FILE}" "sft_gate" 32
fi
if [ ! -f run_logs/metrics_before_opd.json ]; then
  echo "[opd-v2] evaluating SFT full-valid baseline"
  eval_adapter "${START_ADAPTER}" "${VALID_FILE}" "before_opd" 32
fi

BASELINE_GATE_ACC="$(json_value run_logs/metrics_sft_gate.json accuracy)"
BASELINE_FULL_ACC="$(json_value run_logs/metrics_before_opd.json accuracy)"
GATE_MIN_ACC="$(python - "${BASELINE_GATE_ACC}" "${GATE_MARGIN}" <<'PY'
import sys
print(max(0.0, float(sys.argv[1]) - float(sys.argv[2])))
PY
)"
echo "[opd-v2] baseline_gate=${BASELINE_GATE_ACC} gate_min=${GATE_MIN_ACC} baseline_full=${BASELINE_FULL_ACC}"

if [ ! -s "${ROLLOUT_FILE}" ]; then
  echo "[opd-v2] rollout file missing; generating answer-mode rollouts"
  rollout_args=(
    --input data/train_split.json
    --output "${ROLLOUT_FILE}"
    --model_name_or_path "${BASE_MODEL}"
    --adapter_path "${START_ADAPTER}"
    --prompt_mode answer
    --samples_per_question 4
    --temperature 0.8
    --top_p 0.95
    --max_new_tokens 32
    --resume
  )
  if [ "${OPD_LIMIT}" != "0" ]; then
    rollout_args+=(--limit "${OPD_LIMIT}")
  fi
  python scripts/build_opd_rollouts.py "${rollout_args[@]}"
fi

PAIR_SUFFIX=""
if [ "${OPD_LIMIT}" != "0" ]; then
  PAIR_SUFFIX="_limit${OPD_LIMIT}"
fi
PAIR_REAL="data/opd_pairs_v2_real${PAIR_SUFFIX}.jsonl"
PAIR_SYN="data/opd_pairs_v2_real_syn800${PAIR_SUFFIX}.jsonl"
if [ "${REBUILD_V2_PAIRS:-0}" = "1" ] || [ ! -s "${PAIR_REAL}" ]; then
  python scripts/build_opd_pairs_v2.py \
    --rollouts "${ROLLOUT_FILE}" \
    --output "${PAIR_REAL}" \
    --stats_output run_logs/opd_v2_real_stats.json \
    --teacher_pairs "${TEACHER_PAIRS}" \
    --max_synthetic 0 \
    --limit "${OPD_LIMIT}"
fi
if [ "${REBUILD_V2_PAIRS:-0}" = "1" ] || [ ! -s "${PAIR_SYN}" ]; then
  python scripts/build_opd_pairs_v2.py \
    --rollouts "${ROLLOUT_FILE}" \
    --output "${PAIR_SYN}" \
    --stats_output run_logs/opd_v2_real_syn800_stats.json \
    --teacher_pairs "${TEACHER_PAIRS}" \
    --max_synthetic 800 \
    --limit "${OPD_LIMIT}"
fi

declare -A PAIR_FOR=(
  [opd_v2_short_real_b010_lr2e6]="${PAIR_REAL}"
  [opd_v2_short_real_b005_lr2e6]="${PAIR_REAL}"
  [opd_v2_short_real_syn800_b010_lr2e6]="${PAIR_SYN}"
  [opd_v2_short_real_b010_lr1e6]="${PAIR_REAL}"
)
declare -A CONFIG_FOR=(
  [opd_v2_short_real_b010_lr2e6]="configs/opd_v2_b010_lr2e6_rpo020.json"
  [opd_v2_short_real_b005_lr2e6]="configs/opd_v2_b005_lr2e6_rpo020.json"
  [opd_v2_short_real_syn800_b010_lr2e6]="configs/opd_v2_b010_lr2e6_rpo020.json"
  [opd_v2_short_real_b010_lr1e6]="configs/opd_v2_b010_lr1e6_rpo020.json"
)
ALL_CANDIDATES=(
  opd_v2_short_real_b010_lr2e6
  opd_v2_short_real_b005_lr2e6
  opd_v2_short_real_syn800_b010_lr2e6
  opd_v2_short_real_b010_lr1e6
)
CANDIDATES=("${ALL_CANDIDATES[@]}")
if [ -n "${ONLY_CANDIDATE:-}" ]; then
  CANDIDATES=("${ONLY_CANDIDATE}")
  FINALIZE_AFTER_CANDIDATES="${FINALIZE_AFTER_CANDIDATES:-0}"
else
  FINALIZE_AFTER_CANDIDATES="${FINALIZE_AFTER_CANDIDATES:-1}"
fi

FULL_CANDIDATES=()

run_candidate() {
  local tag="$1"
  local pair_file="${PAIR_FOR[$tag]}"
  local config="${CONFIG_FOR[$tag]}"
  local out_dir="outputs/${tag}"
  local adapter="${out_dir}/final_adapter"
  echo "[opd-v2] candidate=${tag} pair=${pair_file} config=${config}"
  test -s "${pair_file}"
  test -s "${config}"

  if [ ! -d "${adapter}" ]; then
    python -m accelerate.commands.launch scripts/train_opd_dpo_lora.py \
      --config "${config}" \
      --train_file "${pair_file}" \
      --model_name_or_path "${BASE_MODEL}" \
      --sft_adapter_path "${START_ADAPTER}" \
      --output_dir "${out_dir}" \
      --gradient_checkpointing
  else
    echo "[opd-v2] found ${adapter}; skip DPO training"
  fi

  local gate_tag="${tag}_gate"
  if [ ! -f "run_logs/metrics_${gate_tag}.json" ] || [ ! -f "run_logs/quality_${gate_tag}.json" ]; then
    eval_adapter "${adapter}" "${GATE_FILE}" "${gate_tag}" 32
  else
    echo "[opd-v2] found gate metrics for ${tag}; skip gate eval"
  fi
  local gate_acc dirty_rate
  gate_acc="$(json_value "run_logs/metrics_${gate_tag}.json" accuracy)"
  dirty_rate="$(json_value "run_logs/quality_${gate_tag}.json" dirty_rate)"
  echo "[opd-v2] gate ${tag}: acc=${gate_acc} dirty=${dirty_rate}"

  if [ "$(float_compare "${dirty_rate}" ">" "${DIRTY_THRESHOLD}")" = "1" ]; then
    echo "[opd-v2] dirty>${DIRTY_THRESHOLD}; running answer-SFT repair for ${tag}"
    local repair_dir="outputs/${tag}_repair"
    adapter="${repair_dir}/final_adapter"
    if [ ! -d "${adapter}" ]; then
      python scripts/train_sft_lora.py \
        --config configs/sft_answer_repair.json \
        --train_file data/sft_answer_train.jsonl \
        --model_name_or_path "${BASE_MODEL}" \
        --adapter_path "${out_dir}/final_adapter" \
        --output_dir "${repair_dir}" \
        --gradient_checkpointing
    fi
    gate_tag="${tag}_gate_repair"
    if [ ! -f "run_logs/metrics_${gate_tag}.json" ] || [ ! -f "run_logs/quality_${gate_tag}.json" ]; then
      eval_adapter "${adapter}" "${GATE_FILE}" "${gate_tag}" 32
    else
      echo "[opd-v2] found repaired gate metrics for ${tag}; skip repaired gate eval"
    fi
    gate_acc="$(json_value "run_logs/metrics_${gate_tag}.json" accuracy)"
    dirty_rate="$(json_value "run_logs/quality_${gate_tag}.json" dirty_rate)"
    echo "[opd-v2] gate repaired ${tag}: acc=${gate_acc} dirty=${dirty_rate}"
  fi

  echo "${adapter}" > "run_logs/adapter_path_${tag}.txt"
  if [ "$(float_compare "${gate_acc}" ">=" "${GATE_MIN_ACC}")" = "1" ]; then
    if [ ! -f "run_logs/metrics_${tag}_full.json" ] || [ ! -f "run_logs/quality_${tag}_full.json" ]; then
      eval_adapter "${adapter}" "${VALID_FILE}" "${tag}_full" 32
    else
      echo "[opd-v2] found full-valid metrics for ${tag}; skip full eval"
    fi
    FULL_CANDIDATES+=("${tag}")
  else
    echo "[opd-v2] skip full valid for ${tag}; gate acc ${gate_acc} < ${GATE_MIN_ACC}"
  fi
}

if [ "${PREP_ONLY:-0}" = "1" ]; then
  echo "[opd-v2] PREP_ONLY=1; stopping after data/pair preparation"
  exit 0
fi

if [ "${SELECT_ONLY:-0}" = "1" ]; then
  for tag in "${ALL_CANDIDATES[@]}"; do
    if [ -f "run_logs/metrics_${tag}_full.json" ]; then
      FULL_CANDIDATES+=("${tag}")
    fi
  done
else
  for tag in "${CANDIDATES[@]}"; do
    run_candidate "${tag}"
  done
fi

if [ "${FINALIZE_AFTER_CANDIDATES}" != "1" ] && [ "${SELECT_ONLY:-0}" != "1" ]; then
  echo "[opd-v2] FINALIZE_AFTER_CANDIDATES=${FINALIZE_AFTER_CANDIDATES}; stopping before selection/final test"
  exit 0
fi

if [ "${#FULL_CANDIDATES[@]}" -eq 0 ]; then
  echo "[opd-v2] no v2 candidate passed gate; final test will use SFT baseline"
  echo "BEST_TAG='baseline_sft'" > run_logs/opd_v2_selection.env
  echo "BEST_ADAPTER='${START_ADAPTER}'" >> run_logs/opd_v2_selection.env
  echo "SELECTED_IS_V2=0" >> run_logs/opd_v2_selection.env
else
  CANDIDATE_CSV="$(IFS=,; echo "${FULL_CANDIDATES[*]}")"
  python scripts/select_best_opd_v2.py \
    --candidates "${CANDIDATE_CSV}" \
    --baseline_metrics run_logs/metrics_before_opd.json \
    --baseline_adapter "${START_ADAPTER}" \
    --selection_json run_logs/opd_v2_selection.json \
    --write_env run_logs/opd_v2_selection.env \
    --report report/OPD_v2_summary.md
fi

# shellcheck disable=SC1091
. run_logs/opd_v2_selection.env

SHOULD_ITER2="0"
if [ "${RUN_ITER2}" = "1" ]; then
  SHOULD_ITER2="1"
elif [ "${RUN_ITER2}" = "auto" ] && [ "${SELECTED_IS_V2}" = "1" ]; then
  SHOULD_ITER2="$(python - "${BEST_V2_ACCURACY:-0}" "${BASELINE_FULL_ACC}" <<'PY'
import sys
best, base = float(sys.argv[1]), float(sys.argv[2])
print("1" if best >= base + 0.01 else "0")
PY
)"
fi

if [ "${SHOULD_ITER2}" = "1" ]; then
  echo "[opd-v2] running lightweight iteration-2 from ${BEST_ADAPTER}"
  python - "${ROLLOUT_FILE}" data/train_split.json data/opd_v2_iter2_subset.json "${ITER2_LIMIT}" <<'PY'
import json, sys
sys.path.insert(0, "scripts")
from data_utils import load_json_auto, get_id

rollouts_path, train_path, out_path, limit_s = sys.argv[1:5]
limit = int(limit_s)
ids = []
with open(rollouts_path, "r", encoding="utf-8") as f:
    for line in f:
        if not line.strip():
            continue
        obj = json.loads(line)
        n = int(obj.get("num_samples", len(obj.get("rollouts", []))))
        c = int(obj.get("num_correct", 0))
        if c == 0 or (0 < c < n):
            ids.append(str(obj.get("id")))
ids = set(ids)
rows = [r for i, r in enumerate(load_json_auto(train_path)) if get_id(r, i) in ids]
if limit > 0:
    rows = rows[:limit]
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(rows, f, ensure_ascii=False, indent=2)
print(f"Wrote {len(rows)} iter2 rows to {out_path}")
PY
  if [ -s data/opd_v2_iter2_subset.json ]; then
    python scripts/build_opd_rollouts.py \
      --input data/opd_v2_iter2_subset.json \
      --output data/opd_v2_rollouts_iter2.jsonl \
      --model_name_or_path "${BASE_MODEL}" \
      --adapter_path "${BEST_ADAPTER}" \
      --prompt_mode answer \
      --samples_per_question 2 \
      --temperature 0.7 \
      --top_p 0.95 \
      --max_new_tokens 32 \
      --resume
    python scripts/build_opd_pairs_v2.py \
      --rollouts data/opd_v2_rollouts_iter2.jsonl \
      --output data/opd_pairs_v2_iter2.jsonl \
      --stats_output run_logs/opd_v2_iter2_stats.json \
      --teacher_pairs "${TEACHER_PAIRS}" \
      --max_synthetic 0
    if [ -s data/opd_pairs_v2_iter2.jsonl ]; then
      python -m accelerate.commands.launch scripts/train_opd_dpo_lora.py \
        --config configs/opd_v2_b010_lr2e6_rpo020.json \
        --train_file data/opd_pairs_v2_iter2.jsonl \
        --model_name_or_path "${BASE_MODEL}" \
        --sft_adapter_path "${BEST_ADAPTER}" \
        --output_dir outputs/opd_v2_iter2 \
        --gradient_checkpointing
      echo "outputs/opd_v2_iter2/final_adapter" > run_logs/adapter_path_opd_v2_iter2.txt
      eval_adapter outputs/opd_v2_iter2/final_adapter "${VALID_FILE}" "opd_v2_iter2_full" 32
      FULL_CANDIDATES+=(opd_v2_iter2)
      CANDIDATE_CSV="$(IFS=,; echo "${FULL_CANDIDATES[*]}")"
      python scripts/select_best_opd_v2.py \
        --candidates "${CANDIDATE_CSV}" \
        --baseline_metrics run_logs/metrics_before_opd.json \
        --baseline_adapter "${START_ADAPTER}" \
        --selection_json run_logs/opd_v2_selection.json \
        --write_env run_logs/opd_v2_selection.env \
        --report report/OPD_v2_summary.md
      # shellcheck disable=SC1091
      . run_logs/opd_v2_selection.env
    fi
  fi
fi

if [ "${SKIP_FINAL_TEST}" != "1" ]; then
  echo "[opd-v2] generating final test CSV with adapter=${BEST_ADAPTER}"
  python scripts/infer_submit.py \
    --model_name_or_path "${BASE_MODEL}" \
    --adapter_path "${BEST_ADAPTER}" \
    --test_file "${TEST_FILE}" \
    --output_csv submit_opd_v2_answer_only_best.csv \
    --raw_output run_logs/test_opd_v2_answer_only_best_raw.jsonl \
    --prompt_mode answer \
    --self_consistency_k 1 \
    --temperature 0.0 \
    --max_new_tokens 32 \
    --answer_extraction_policy first_line
fi

echo "[opd-v2] done=$(date -Is)"
echo "[opd-v2] selection: run_logs/opd_v2_selection.json"
echo "[opd-v2] report: report/OPD_v2_summary.md"
echo "[opd-v2] submission: submit_opd_v2_answer_only_best.csv"
