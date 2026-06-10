#!/usr/bin/env bash
#SBATCH --partition=a800
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=4G
#SBATCH --time=01:30:00
#SBATCH --job-name=math-env-install
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

export VIRTUAL_ENV=/remote-home1/cxzhang/codex_envs/math_solver_py38_cu118
export PATH="$VIRTUAL_ENV/bin:$PATH"
REQ=/remote-home1/cxzhang/codex_runs/_env_setup/requirements-cluster-py38-cu118.txt

which python
python -c 'import sys; print(sys.executable); print(sys.version)'
python -m ensurepip --upgrade || true
python -m pip install --upgrade 'pip<25' setuptools wheel
python -m pip install -r "$REQ"
python -c 'import torch, transformers, peft, trl, datasets, accelerate, pandas; print("ENV_OK"); print("torch", torch.__version__, "cuda", torch.version.cuda); print("transformers", transformers.__version__); print("trl", trl.__version__)'
