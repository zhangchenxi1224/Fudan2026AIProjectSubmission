#!/usr/bin/env bash
set -euo pipefail
# Run from project root after ./download_data.sh and pip install -r requirements.txt
python scripts/check_data.py --train data/train.json --test data/test.json
python scripts/split_train_valid.py --input data/train.json --train_out data/train_split.json --valid_out data/valid.json --valid_ratio 0.1 --seed 2026
python scripts/build_sft_data.py --input data/train_split.json --output data/sft_answer_train.jsonl --mode answer
python scripts/build_sft_data.py --input data/valid.json --output data/sft_answer_valid.jsonl --mode answer
accelerate launch scripts/train_sft_lora.py \
  --config configs/sft_answer.json \
  --train_file data/sft_answer_train.jsonl \
  --valid_file data/sft_answer_valid.jsonl \
  --output_dir outputs/sft_answer \
  --gradient_checkpointing
python scripts/infer_submit.py \
  --test_file data/valid.json \
  --output_csv run_logs/valid_sft_answer.csv \
  --raw_output run_logs/valid_sft_answer_raw.jsonl \
  --adapter_path outputs/sft_answer/final_adapter \
  --prompt_mode answer \
  --max_new_tokens 64
python scripts/eval_local.py \
  --gold_file data/valid.json \
  --pred_csv run_logs/valid_sft_answer.csv \
  --error_csv run_logs/errors_sft_answer.csv \
  --metrics_json run_logs/metrics_sft_answer.json
python scripts/infer_submit.py \
  --test_file data/test.json \
  --output_csv submit_sft_answer.csv \
  --raw_output run_logs/test_sft_answer_raw.jsonl \
  --adapter_path outputs/sft_answer/final_adapter \
  --prompt_mode answer \
  --max_new_tokens 64
python scripts/summarize_results.py
