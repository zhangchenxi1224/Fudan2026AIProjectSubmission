#!/usr/bin/env bash
set -euo pipefail

# Prompt-only experiment: no fine-tuning. Compare direct answer, zero-shot CoT,
# and few-shot CoT on the same local validation split.

python scripts/check_data.py --train data/train.json --test data/test.json
python scripts/split_train_valid.py --input data/train.json --train_out data/train_split.json --valid_out data/valid.json --valid_ratio 0.1 --seed 2026
python scripts/build_fewshot_examples.py --output data/fewshot_cot_examples.jsonl --k 5

python scripts/infer_submit.py \
  --test_file data/valid.json \
  --output_csv run_logs/valid_prompt_answer.csv \
  --raw_output run_logs/valid_prompt_answer_raw.jsonl \
  --prompt_mode answer \
  --max_new_tokens 64
python scripts/eval_local.py \
  --gold_file data/valid.json \
  --pred_csv run_logs/valid_prompt_answer.csv \
  --error_csv run_logs/errors_prompt_answer.csv \
  --metrics_json run_logs/metrics_prompt_answer.json

python scripts/infer_submit.py \
  --test_file data/valid.json \
  --output_csv run_logs/valid_prompt_zero_cot.csv \
  --raw_output run_logs/valid_prompt_zero_cot_raw.jsonl \
  --prompt_mode cot \
  --max_new_tokens 192
python scripts/eval_local.py \
  --gold_file data/valid.json \
  --pred_csv run_logs/valid_prompt_zero_cot.csv \
  --error_csv run_logs/errors_prompt_zero_cot.csv \
  --metrics_json run_logs/metrics_prompt_zero_cot.json

python scripts/infer_submit.py \
  --test_file data/valid.json \
  --output_csv run_logs/valid_prompt_fewshot_cot.csv \
  --raw_output run_logs/valid_prompt_fewshot_cot_raw.jsonl \
  --prompt_mode cot \
  --fewshot_file data/fewshot_cot_examples.jsonl \
  --fewshot_k 5 \
  --max_new_tokens 192
python scripts/eval_local.py \
  --gold_file data/valid.json \
  --pred_csv run_logs/valid_prompt_fewshot_cot.csv \
  --error_csv run_logs/errors_prompt_fewshot_cot.csv \
  --metrics_json run_logs/metrics_prompt_fewshot_cot.json

python scripts/infer_submit.py \
  --test_file data/test.json \
  --output_csv submit_prompt_fewshot_cot.csv \
  --raw_output run_logs/test_prompt_fewshot_cot_raw.jsonl \
  --prompt_mode cot \
  --fewshot_file data/fewshot_cot_examples.jsonl \
  --fewshot_k 5 \
  --max_new_tokens 192
python scripts/summarize_results.py
