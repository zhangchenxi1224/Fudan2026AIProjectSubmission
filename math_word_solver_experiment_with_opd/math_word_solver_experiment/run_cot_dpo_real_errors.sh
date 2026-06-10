#!/usr/bin/env bash
set -euo pipefail

# Stronger DPO variant: sample CoT-SFT responses on train_split, use real wrong
# answers as rejected responses, and fall back to answer perturbation only when
# no wrong sample is found.

python scripts/check_data.py --train data/train.json --test data/test.json
python scripts/split_train_valid.py --input data/train.json --train_out data/train_split.json --valid_out data/valid.json --valid_ratio 0.1 --seed 2026

python scripts/build_cot_with_teacher.py \
  --input data/train_split.json \
  --output data/train_cot_teacher.jsonl \
  --allow_fallback
python scripts/build_sft_data.py --input data/train_cot_teacher.jsonl --output data/sft_cot_train.jsonl --mode cot --cot_field solution
python scripts/build_sft_data.py --input data/valid.json --output data/sft_cot_valid.jsonl --mode cot

accelerate launch scripts/train_sft_lora.py \
  --config configs/sft_cot.json \
  --train_file data/sft_cot_train.jsonl \
  --valid_file data/sft_cot_valid.jsonl \
  --output_dir outputs/cot_sft \
  --gradient_checkpointing

python scripts/infer_submit.py \
  --test_file data/train_split.json \
  --output_csv run_logs/train_cot_sft_sample.csv \
  --raw_output run_logs/train_cot_sft_sample_raw.jsonl \
  --adapter_path outputs/cot_sft/final_adapter \
  --prompt_mode cot \
  --self_consistency_k 3 \
  --temperature 0.8 \
  --max_new_tokens 192

python scripts/build_dpo_from_model_errors.py \
  --gold_file data/train_split.json \
  --chosen_file data/sft_cot_train.jsonl \
  --raw_file run_logs/train_cot_sft_sample_raw.jsonl \
  --output data/dpo_pairs_real_errors.jsonl \
  --fallback_perturb

accelerate launch scripts/train_dpo_lora.py \
  --config configs/dpo.json \
  --train_file data/dpo_pairs_real_errors.jsonl \
  --output_dir outputs/dpo_real_errors \
  --sft_adapter_path outputs/cot_sft/final_adapter

python scripts/infer_submit.py \
  --test_file data/valid.json \
  --output_csv run_logs/valid_cot_dpo_real_sc5.csv \
  --raw_output run_logs/valid_cot_dpo_real_sc5_raw.jsonl \
  --adapter_path outputs/dpo_real_errors/final_adapter \
  --prompt_mode cot \
  --self_consistency_k 5 \
  --temperature 0.7 \
  --max_new_tokens 192
python scripts/eval_local.py \
  --gold_file data/valid.json \
  --pred_csv run_logs/valid_cot_dpo_real_sc5.csv \
  --error_csv run_logs/errors_cot_dpo_real_sc5.csv \
  --metrics_json run_logs/metrics_cot_dpo_real_sc5.json

python scripts/infer_submit.py \
  --test_file data/test.json \
  --output_csv submit_cot_dpo_real_sc5.csv \
  --raw_output run_logs/test_cot_dpo_real_sc5_raw.jsonl \
  --adapter_path outputs/dpo_real_errors/final_adapter \
  --prompt_mode cot \
  --self_consistency_k 5 \
  --temperature 0.7 \
  --max_new_tokens 192
python scripts/summarize_results.py
