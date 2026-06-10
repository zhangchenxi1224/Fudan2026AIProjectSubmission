$ErrorActionPreference = "Stop"

# Optional stronger run. Teacher API variables are needed for real CoT/augmentation:
# $env:TEACHER_BASE_URL = "https://YOUR-ENDPOINT/v1"
# $env:TEACHER_API_KEY = "..."
# $env:TEACHER_MODEL = "..."
$env:TEACHER_BASE_URL = if ($env:TEACHER_BASE_URL) { $env:TEACHER_BASE_URL } else { "https://aigw.sotatts.online/v1" }
$env:TEACHER_MODEL = if ($env:TEACHER_MODEL) { $env:TEACHER_MODEL } else { "gpt-5.4" }
$env:TEACHER_API_KEY_ENV = if ($env:TEACHER_API_KEY_ENV) { $env:TEACHER_API_KEY_ENV } else { "AIGW_API_KEY" }
$TeacherCotFile = if ($env:TEACHER_COT_FILE) { $env:TEACHER_COT_FILE } else { "data\train_cot_teacher_real.jsonl" }
$TeacherWorkers = if ($env:TEACHER_WORKERS) { $env:TEACHER_WORKERS } else { "4" }
$TeacherMinOk = if ($env:TEACHER_MIN_OK) { $env:TEACHER_MIN_OK } else { "10800" }

if (-not $env:AIGW_API_KEY -and -not $env:TEACHER_API_KEY) {
  throw "Missing AIGW_API_KEY/TEACHER_API_KEY; refusing to build fallback CoT."
}

python scripts\check_data.py --train data\train.json --test data\test.json
python scripts\split_train_valid.py --input data\train.json --train_out data\train_split.json --valid_out data\valid.json --valid_ratio 0.1 --seed 2026

python scripts\build_cot_with_teacher_parallel.py `
  --input data\train_split.json `
  --output $TeacherCotFile `
  --workers $TeacherWorkers
python scripts\check_teacher_cot.py --input $TeacherCotFile --min_ok $TeacherMinOk
python scripts\build_sft_data.py --input $TeacherCotFile --output data\sft_cot_train.jsonl --mode cot --cot_field solution
python scripts\build_sft_data.py --input data\valid.json --output data\sft_cot_valid.jsonl --mode cot

accelerate launch scripts\train_sft_lora.py `
  --config configs\sft_cot.json `
  --train_file data\sft_cot_train.jsonl `
  --valid_file data\sft_cot_valid.jsonl `
  --output_dir outputs\cot_sft `
  --gradient_checkpointing

python scripts\build_dpo_data.py --input data\sft_cot_train.jsonl --output data\dpo_pairs.jsonl
accelerate launch scripts\train_dpo_lora.py `
  --config configs\dpo.json `
  --train_file data\dpo_pairs.jsonl `
  --output_dir outputs\dpo `
  --sft_adapter_path outputs\cot_sft\final_adapter

python scripts\infer_submit.py `
  --test_file data\valid.json `
  --output_csv run_logs\valid_cot_dpo_sc5.csv `
  --raw_output run_logs\valid_cot_dpo_sc5_raw.jsonl `
  --adapter_path outputs\dpo\final_adapter `
  --prompt_mode cot `
  --self_consistency_k 5 `
  --temperature 0.7 `
  --max_new_tokens 192
python scripts\eval_local.py `
  --gold_file data\valid.json `
  --pred_csv run_logs\valid_cot_dpo_sc5.csv `
  --error_csv run_logs\errors_cot_dpo_sc5.csv `
  --metrics_json run_logs\metrics_cot_dpo_sc5.json

python scripts\infer_submit.py `
  --test_file data\test.json `
  --output_csv submit_cot_dpo_sc5.csv `
  --raw_output run_logs\test_cot_dpo_sc5_raw.jsonl `
  --adapter_path outputs\dpo\final_adapter `
  --prompt_mode cot `
  --self_consistency_k 5 `
  --temperature 0.7 `
  --max_new_tokens 192
python scripts\summarize_results.py
