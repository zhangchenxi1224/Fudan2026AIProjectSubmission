#!/usr/bin/env bash
set -Eeuo pipefail

mkdir -p logs run_logs outputs report

submit_eval() {
  sbatch --parsable \
    --job-name=opd-k1max128 \
    --partition=fnlp-4090 \
    --gres=gpu:1 \
    --cpus-per-task=12 \
    --mem-per-cpu=4G \
    --time=03:00:00 \
    --output=logs/opd-k1max128-%j.out \
    --error=logs/opd-k1max128-%j.err \
    --export=ALL,VARIANT_TAG=opd_iter1_k1_max128,ADAPTER_PATH=outputs/opd_dpo_iter1/final_adapter,SELF_CONSISTENCY_K=1,TEMPERATURE=0.0,MAX_NEW_TOKENS=128 \
    run_opd_eval_variant_cluster.sh
}

submit_candidate() {
  local tag="$1"
  local config="$2"
  local job_name="$3"
  sbatch --parsable \
    --job-name="${job_name}" \
    --partition=fnlp-4090 \
    --gres=gpu:1 \
    --cpus-per-task=12 \
    --mem-per-cpu=4G \
    --time=06:00:00 \
    --output="logs/${job_name}-%j.out" \
    --error="logs/${job_name}-%j.err" \
    --export=ALL,CANDIDATE_TAG="${tag}",DPO_CONFIG="${config}",SELF_CONSISTENCY_K=1,TEMPERATURE=0.0,MAX_NEW_TOKENS=128 \
    run_opd_candidate_cluster.sh
}

jid_eval=$(submit_eval)
jid_b005=$(submit_candidate "opd_lr5e6_b005" "configs/opd_dpo_lr5e6_b005.json" "opd-lr5-b05")
jid_b010=$(submit_candidate "opd_lr5e6_b010" "configs/opd_dpo_lr5e6_b010.json" "opd-lr5-b10")
jid_rpo=$(submit_candidate "opd_lr5e6_b005_rpo010" "configs/opd_dpo_lr5e6_b005_rpo010.json" "opd-rpo-a01")

echo "submitted eval_k1=${jid_eval}"
echo "submitted lr5_b005=${jid_b005}"
echo "submitted lr5_b010=${jid_b010}"
echo "submitted rpo010=${jid_rpo}"
squeue -j "${jid_eval},${jid_b005},${jid_b010},${jid_rpo}"
