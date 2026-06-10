#!/usr/bin/env bash
#SBATCH --partition=fnlp-4090
#SBATCH --job-name=watch-cot-sft
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=1G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
mkdir -p logs

ADAPTER_FILE="outputs/cot_sft/final_adapter/adapter_model.safetensors"
SUBMIT_FILE=".cot_sft_infer_submitted"

echo "watching ${ADAPTER_FILE}"
date
while [ ! -f "${ADAPTER_FILE}" ]; do
  sleep 60
  date
done

if [ -f "${SUBMIT_FILE}" ]; then
  echo "CoT-SFT inference was already submitted:"
  cat "${SUBMIT_FILE}"
  exit 0
fi

job_output="$(sbatch run_cot_sft_infer_4090.sbatch)"
echo "${job_output}" | tee "${SUBMIT_FILE}"
