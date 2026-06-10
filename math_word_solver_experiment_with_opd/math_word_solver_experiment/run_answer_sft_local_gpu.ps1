param(
  [int]$Epochs = 1,
  [int]$MaxLength = 384,
  [int]$TrainBatch = 1,
  [int]$GradAccum = 16,
  [string]$ModelPath = "models\Qwen2.5-0.5B-Instruct",
  [switch]$SmokeTest,
  [switch]$SkipInference
)

$ErrorActionPreference = "Stop"

$Python = Join-Path $PSScriptRoot ".venv-gpu\Scripts\python.exe"
if (-not (Test-Path $Python)) {
  throw "Local GPU venv not found: $Python"
}

$ResolvedModelPath = Join-Path $PSScriptRoot $ModelPath
if (Test-Path $ResolvedModelPath) {
  $ModelNameOrPath = $ResolvedModelPath
} else {
  $ModelNameOrPath = $ModelPath
}

function Invoke-LocalPython {
  & $Python @args
  if ($LASTEXITCODE -ne 0) {
    throw "Python command failed with exit code ${LASTEXITCODE}: $($args -join ' ')"
  }
}

$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"

Invoke-LocalPython scripts\check_data.py --train data\train.json --test data\test.json
Invoke-LocalPython scripts\split_train_valid.py --input data\train.json --train_out data\train_split.json --valid_out data\valid.json --valid_ratio 0.1 --seed 2026

if ($SmokeTest) {
  $TrainFile = "data\sft_answer_train_smoke.jsonl"
  $ValidFile = "data\sft_answer_valid_smoke.jsonl"
  $OutputDir = "outputs\sft_answer_local_smoke"
  Invoke-LocalPython scripts\build_sft_data.py --input data\train_split.json --output $TrainFile --mode answer --limit 64
  Invoke-LocalPython scripts\build_sft_data.py --input data\valid.json --output $ValidFile --mode answer --limit 16
} else {
  $TrainFile = "data\sft_answer_train.jsonl"
  $ValidFile = "data\sft_answer_valid.jsonl"
  $OutputDir = "outputs\sft_answer_local"
  Invoke-LocalPython scripts\build_sft_data.py --input data\train_split.json --output $TrainFile --mode answer
  Invoke-LocalPython scripts\build_sft_data.py --input data\valid.json --output $ValidFile --mode answer
}

Invoke-LocalPython scripts\train_sft_lora.py `
  --config configs\sft_answer.json `
  --model_name_or_path $ModelNameOrPath `
  --train_file $TrainFile `
  --valid_file $ValidFile `
  --output_dir $OutputDir `
  --gradient_checkpointing `
  --per_device_train_batch_size $TrainBatch `
  --gradient_accumulation_steps $GradAccum `
  --num_train_epochs $Epochs `
  --max_length $MaxLength `
  --save_steps 1000 `
  --logging_steps 10

if (-not $SkipInference) {
  Invoke-LocalPython scripts\infer_submit.py `
    --test_file data\valid.json `
    --output_csv run_logs\valid_sft_answer_local.csv `
    --raw_output run_logs\valid_sft_answer_local_raw.jsonl `
    --model_name_or_path $ModelNameOrPath `
    --adapter_path "$OutputDir\final_adapter" `
    --prompt_mode answer `
    --max_new_tokens 64
  Invoke-LocalPython scripts\eval_local.py `
    --gold_file data\valid.json `
    --pred_csv run_logs\valid_sft_answer_local.csv `
    --error_csv run_logs\errors_sft_answer_local.csv `
    --metrics_json run_logs\metrics_sft_answer_local.json
}
