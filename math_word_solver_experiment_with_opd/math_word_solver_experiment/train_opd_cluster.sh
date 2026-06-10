#!/usr/bin/env bash
set -Eeuo pipefail

trap 'rc=$?; echo "[cluster] ERROR rc=${rc} line=${LINENO} cmd=${BASH_COMMAND}" >&2; exit ${rc}' ERR

run_step() {
  echo "[cluster] >>> $*"
  "$@"
  echo "[cluster] <<< ok: $*"
}

ENV_DIR="${ENV_DIR:-/remote-home1/cxzhang/codex_envs/math_solver_opd_py310}"
BASE_MODEL="${BASE_MODEL:-models/Qwen2.5-0.5B-Instruct}"
OPD_SAMPLES="${OPD_SAMPLES:-4}"
OPD_ITER="${OPD_ITER:-1}"
TEACHER_MODE="${TEACHER_MODE:-none}"
ALLOW_GOLD_FALLBACK="${ALLOW_GOLD_FALLBACK:-1}"
SKIP_FINAL_TEST="${SKIP_FINAL_TEST:-1}"

echo "[cluster] activating env: ${ENV_DIR}"
source "${ENV_DIR}/bin/activate"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export HF_HOME="${HF_HOME:-/remote-home1/cxzhang/.cache/huggingface}"

echo "[cluster] python: $(command -v python)"
python --version
python - <<'PY'
import torch
print("torch", torch.__version__, "cuda_runtime", torch.version.cuda, "cuda", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu", torch.cuda.get_device_name(0))
PY

echo "[cluster] downloading local base model if needed"
echo "[cluster] >>> bash download_qwen_modelscope.sh ${BASE_MODEL}"
if bash download_qwen_modelscope.sh "${BASE_MODEL}"; then
  download_rc=0
else
  download_rc=$?
fi
if [ "${download_rc}" -ne 0 ]; then
  echo "[cluster] downloader returned rc=${download_rc}; verifying model files before deciding whether to stop" >&2
fi
python - "${BASE_MODEL}" <<'PY'
from pathlib import Path
import sys

model_dir = Path(sys.argv[1])
required = [
    "config.json",
    "generation_config.json",
    "merges.txt",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
]
missing = [name for name in required if not (model_dir / name).is_file() or (model_dir / name).stat().st_size <= 0]
if missing:
    raise SystemExit(f"missing or empty model files in {model_dir}: {missing}")
print(f"[cluster] verified {len(required)} model files in {model_dir}")
PY
echo "[cluster] <<< ok: model files ready"
echo "[cluster] model download complete"

echo "[cluster] checking and splitting data"
run_step python scripts/check_data.py --train data/train.json --test data/test.json
run_step python scripts/split_train_valid.py \
  --input data/train.json \
  --train_out data/train_split.json \
  --valid_out data/valid.json \
  --valid_ratio 0.1 \
  --seed 2026

echo "[cluster] building answer SFT data"
run_step python scripts/build_sft_data.py --input data/train_split.json --output data/sft_answer_train.jsonl --mode answer
run_step python scripts/build_sft_data.py --input data/valid.json --output data/sft_answer_valid.jsonl --mode answer

echo "[cluster] training answer SFT start adapter"
run_step python -m accelerate.commands.launch scripts/train_sft_lora.py \
  --config configs/sft_answer.json \
  --model_name_or_path "${BASE_MODEL}" \
  --train_file data/sft_answer_train.jsonl \
  --valid_file data/sft_answer_valid.jsonl \
  --output_dir outputs/sft_answer \
  --gradient_checkpointing

echo "[cluster] running OPD"
START_ADAPTER=outputs/sft_answer/final_adapter \
BASE_MODEL="${BASE_MODEL}" \
PROMPT_MODE=answer \
OPD_SAMPLES="${OPD_SAMPLES}" \
OPD_ITER="${OPD_ITER}" \
TEACHER_MODE="${TEACHER_MODE}" \
ALLOW_GOLD_FALLBACK="${ALLOW_GOLD_FALLBACK}" \
SKIP_FINAL_TEST="${SKIP_FINAL_TEST}" \
run_step bash run_opd.sh

echo "[cluster] done"
