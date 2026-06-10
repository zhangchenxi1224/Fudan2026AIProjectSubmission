#!/usr/bin/env bash
#SBATCH --partition=a800
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=2G
#SBATCH --time=00:10:00
#SBATCH --job-name=math-dpo-check
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

export VIRTUAL_ENV=/remote-home1/cxzhang/codex_envs/math_solver_py38_cu118
export PATH="$VIRTUAL_ENV/bin:$PATH"

python -c 'import inspect; from trl import DPOConfig, DPOTrainer; print("DPO_IMPORT_OK"); print("has_max_length", "max_length" in inspect.signature(DPOConfig.__init__).parameters); print("has_max_prompt_length", "max_prompt_length" in inspect.signature(DPOConfig.__init__).parameters); print("trainer_has_tokenizer", "tokenizer" in inspect.signature(DPOTrainer.__init__).parameters); print("trainer_has_processing_class", "processing_class" in inspect.signature(DPOTrainer.__init__).parameters)'
