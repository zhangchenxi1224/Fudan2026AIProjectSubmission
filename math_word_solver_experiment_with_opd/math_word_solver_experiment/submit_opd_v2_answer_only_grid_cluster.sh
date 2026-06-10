#!/usr/bin/env bash
set -Eeuo pipefail

PARTITION="${PARTITION:-fnlp-4090}"
GPUS="${GPUS:-1}"
CPUS="${CPUS:-12}"
MEM_PER_CPU="${MEM_PER_CPU:-4G}"
PREP_TIME="${PREP_TIME:-03:00:00}"
CANDIDATE_TIME="${CANDIDATE_TIME:-06:00:00}"
SELECT_TIME="${SELECT_TIME:-04:00:00}"

mkdir -p logs

prep_job="$(
  sbatch --parsable \
    --job-name=opd-v2-prep \
    --partition="${PARTITION}" \
    --gres="gpu:${GPUS}" \
    --cpus-per-task="${CPUS}" \
    --mem-per-cpu="${MEM_PER_CPU}" \
    --time="${PREP_TIME}" \
    --output=logs/opd-v2-prep-%j.out \
    --error=logs/opd-v2-prep-%j.err \
    --wrap='PREP_ONLY=1 SKIP_FINAL_TEST=1 RUN_ITER2=0 bash run_opd_v2_answer_only_grid.sh'
)"
echo "[opd-v2-submit] prep_job=${prep_job}"

array_dependency="${ARRAY_DEPENDENCY:-afterok:${prep_job}}"
array_job="$(
  sbatch --parsable \
    --dependency="${array_dependency}" \
    --array=0-3 \
    --job-name=opd-v2-cand \
    --partition="${PARTITION}" \
    --gres="gpu:${GPUS}" \
    --cpus-per-task="${CPUS}" \
    --mem-per-cpu="${MEM_PER_CPU}" \
    --time="${CANDIDATE_TIME}" \
    --output=logs/opd-v2-cand-%A_%a.out \
    --error=logs/opd-v2-cand-%A_%a.err \
    --wrap='case "$SLURM_ARRAY_TASK_ID" in 0) tag=opd_v2_short_real_b010_lr2e6 ;; 1) tag=opd_v2_short_real_b005_lr2e6 ;; 2) tag=opd_v2_short_real_syn800_b010_lr2e6 ;; 3) tag=opd_v2_short_real_b010_lr1e6 ;; *) echo "bad SLURM_ARRAY_TASK_ID=$SLURM_ARRAY_TASK_ID" >&2; exit 2 ;; esac; ONLY_CANDIDATE="$tag" FINALIZE_AFTER_CANDIDATES=0 SKIP_FINAL_TEST=1 RUN_ITER2=0 bash run_opd_v2_answer_only_grid.sh'
)"
echo "[opd-v2-submit] candidate_array_job=${array_job}"

select_job="$(
  sbatch --parsable \
    --dependency="afterok:${array_job}" \
    --job-name=opd-v2-select \
    --partition="${PARTITION}" \
    --gres="gpu:${GPUS}" \
    --cpus-per-task="${CPUS}" \
    --mem-per-cpu="${MEM_PER_CPU}" \
    --time="${SELECT_TIME}" \
    --output=logs/opd-v2-select-%j.out \
    --error=logs/opd-v2-select-%j.err \
    --wrap='SELECT_ONLY=1 bash run_opd_v2_answer_only_grid.sh'
)"
echo "[opd-v2-submit] select_job=${select_job}"
echo "[opd-v2-submit] monitor: squeue -u ${USER}"
