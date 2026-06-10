#!/usr/bin/env bash
#SBATCH --partition=a800
#SBATCH --job-name=math-dpo-smoke
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=6G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
mkdir -p logs outputs run_logs data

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

head -n 32 data/dpo_pairs.jsonl > data/dpo_pairs_smoke.jsonl

python -m accelerate.commands.launch \
  --num_processes 1 \
  --mixed_precision bf16 \
  scripts/train_dpo_lora.py \
  --config configs/dpo.json \
  --model_name_or_path models/Qwen2.5-0.5B-Instruct \
  --train_file data/dpo_pairs_smoke.jsonl \
  --output_dir outputs/dpo_smoke \
  --sft_adapter_path outputs/cot_sft/final_adapter \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 1 \
  --max_steps 2
