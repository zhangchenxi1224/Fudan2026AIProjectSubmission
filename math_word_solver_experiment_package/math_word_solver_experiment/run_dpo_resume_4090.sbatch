#!/usr/bin/env bash
#SBATCH --partition=fnlp-4090
#SBATCH --job-name=math-dpo-resume
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem-per-cpu=4G
#SBATCH --time=24:00:00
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

export VIRTUAL_ENV=/remote-home1/cxzhang/codex_envs/math_solver_py38_cu118
export PATH="$VIRTUAL_ENV/bin:$PATH"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

which python
python --version
nvidia-smi -L
python -c 'import torch; print("preflight", torch.__version__, torch.cuda.is_available()); assert torch.cuda.is_available()'

chmod +x run_dpo_resume_cluster.sh
echo "== resume command =="
echo "bash run_dpo_resume_cluster.sh"
bash run_dpo_resume_cluster.sh
