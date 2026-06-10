#!/usr/bin/env bash
#SBATCH --partition=a800
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=2G
#SBATCH --time=00:05:00
#SBATCH --job-name=math-env-smoke
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

if [ -f /etc/profile.d/modules.sh ]; then
  . /etc/profile.d/modules.sh
  module load cuda/11.8 || true
fi

export VIRTUAL_ENV=/remote-home1/cxzhang/codex_envs/math_solver_py38_cu118
export PATH="$VIRTUAL_ENV/bin:$PATH"
which python
python -c 'import os, site, sys, importlib.util; print(sys.executable); print(sys.version); print(site.getsitepackages()); print(sys.path); p="/remote-home1/cxzhang/codex_envs/math_solver_py38_cu118/lib/python3.8/site-packages/torch"; print("torch_dir_exists", os.path.isdir(p)); print("torch_spec", importlib.util.find_spec("torch"))'
ls -ld /remote-home1/cxzhang/codex_envs/math_solver_py38_cu118/lib/python3.8/site-packages || true
ls -ld /remote-home1/cxzhang/codex_envs/math_solver_py38_cu118/lib/python3.8/site-packages/torch || true
nvidia-smi -L
python -c 'import torch; print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available()); print("bf16", torch.cuda.is_bf16_supported() if torch.cuda.is_available() else None); x=torch.ones((1024,1024), device="cuda"); print(float((x@x).sum().item()))'
