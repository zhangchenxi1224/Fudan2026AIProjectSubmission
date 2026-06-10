#!/usr/bin/env bash
#SBATCH --job-name=opd-dpo-resume
#SBATCH --partition=fnlp-4090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem-per-cpu=4G
#SBATCH --time=08:00:00
#SBATCH --output=logs/opd-dpo-resume-%j.out
#SBATCH --error=logs/opd-dpo-resume-%j.err

set -Eeuo pipefail

cd /remote-home1/cxzhang/codex_runs/math-opd-4090-train5/math_word_solver_experiment
bash resume_opd_remaining_cluster.sh
