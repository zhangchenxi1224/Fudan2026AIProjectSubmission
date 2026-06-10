#!/usr/bin/env bash
#SBATCH --partition=a800
#SBATCH --job-name=math-dpo-recover
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem-per-cpu=6G
#SBATCH --time=36:00:00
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

which python
python --version
nvidia-smi -L
python -c 'import torch; print("preflight", torch.__version__, torch.cuda.is_available(), torch.cuda.is_bf16_supported()); assert torch.cuda.is_available()'

chmod +x run_dpo_recover_cluster.sh
echo "== recovery command =="
echo "bash run_dpo_recover_cluster.sh"
bash run_dpo_recover_cluster.sh
