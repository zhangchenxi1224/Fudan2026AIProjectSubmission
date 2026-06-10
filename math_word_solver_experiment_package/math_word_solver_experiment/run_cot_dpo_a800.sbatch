#!/usr/bin/env bash
#SBATCH --partition=a800
#SBATCH --job-name=math-cot-dpo
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem-per-cpu=6G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
mkdir -p logs

echo "== job info =="
date
hostname
pwd
echo "SLURM_JOB_ID=${SLURM_JOB_ID:-}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"

if [ -f /etc/profile.d/modules.sh ]; then
  . /etc/profile.d/modules.sh
  module purge || true
  module load cuda/11.8 || true
fi

export VIRTUAL_ENV=/remote-home1/cxzhang/codex_envs/math_solver_py38_cu118
export PATH="$VIRTUAL_ENV/bin:$PATH"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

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

which python
python --version
nvidia-smi -L
python -c 'import torch; print("preflight", torch.__version__, torch.cuda.is_available(), torch.cuda.is_bf16_supported()); assert torch.cuda.is_available()'

chmod +x run_cot_dpo_cluster.sh
echo "== training command =="
echo "bash run_cot_dpo_cluster.sh"
bash run_cot_dpo_cluster.sh
