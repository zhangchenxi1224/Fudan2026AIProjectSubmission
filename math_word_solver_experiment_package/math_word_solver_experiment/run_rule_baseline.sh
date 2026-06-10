#!/usr/bin/env bash
set -euo pipefail

python scripts/check_data.py --train data/train.json --test data/test.json
python scripts/split_train_valid.py --input data/train.json --train_out data/train_split.json --valid_out data/valid.json --valid_ratio 0.1 --seed 2026

python scripts/rule_baseline.py \
  --input data/valid.json \
  --output_csv run_logs/valid_rule_baseline.csv \
  --raw_output run_logs/valid_rule_baseline_raw.jsonl
python scripts/eval_local.py \
  --gold_file data/valid.json \
  --pred_csv run_logs/valid_rule_baseline.csv \
  --error_csv run_logs/errors_rule_baseline.csv \
  --metrics_json run_logs/metrics_rule_baseline.json
python scripts/error_analysis.py --gold_file data/valid.json --pred_csv run_logs/valid_rule_baseline.csv

python scripts/rule_baseline.py \
  --input data/test.json \
  --output_csv submit_rule_baseline.csv \
  --raw_output run_logs/test_rule_baseline_raw.jsonl

python scripts/summarize_results.py
