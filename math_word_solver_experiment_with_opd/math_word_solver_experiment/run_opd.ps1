param(
  [string]$BaseModel = "",
  [string]$StartAdapter = "outputs\sft_answer_local_smoke\final_adapter",
  [ValidateSet("answer", "cot")]
  [string]$PromptMode = "answer",
  [int]$Samples = 2,
  [int]$Limit = 100,
  [int]$Iterations = 1,
  [ValidateSet("none", "api")]
  [string]$TeacherMode = "none",
  [bool]$AllowGoldFallback = $true,
  [int]$ValidLimit = 0,
  [switch]$SkipFinalTest,
  [switch]$SkipBeforeEval,
  [string]$Python = ""
)

$ErrorActionPreference = "Stop"

if (-not $Python) {
  $LocalPython = Join-Path $PSScriptRoot ".venv-gpu\Scripts\python.exe"
  if (Test-Path $LocalPython) {
    $Python = $LocalPython
  } else {
    $Python = "python"
  }
}

if (-not $BaseModel) {
  $LocalModel = Join-Path $PSScriptRoot "models\Qwen2.5-0.5B-Instruct"
  if (Test-Path $LocalModel) {
    $BaseModel = $LocalModel
  } else {
    $BaseModel = "Qwen/Qwen2.5-0.5B-Instruct"
  }
}

function Invoke-LocalPython {
  & $Python @args
  if ($LASTEXITCODE -ne 0) {
    throw "Python command failed with exit code ${LASTEXITCODE}: $($args -join ' ')"
  }
}

New-Item -ItemType Directory -Force -Path data, run_logs, outputs, report | Out-Null

if (-not (Test-Path "data\train_split.json") -or -not (Test-Path "data\valid.json")) {
  Invoke-LocalPython scripts\check_data.py --train data\train.json --test data\test.json
  Invoke-LocalPython scripts\split_train_valid.py --input data\train.json --train_out data\train_split.json --valid_out data\valid.json --valid_ratio 0.1 --seed 2026
}

if (-not (Test-Path $StartAdapter)) {
  throw "Start adapter not found: $StartAdapter. Run .\run_answer_sft_local_gpu.ps1 -SmokeTest -SkipInference first, or pass -StartAdapter."
}

$ValidFile = "data\valid.json"
if ($ValidLimit -gt 0) {
  $ValidFile = "data\valid_opd_smoke.json"
  Invoke-LocalPython scripts\subset_json.py --input data\valid.json --output $ValidFile --limit $ValidLimit
}

if (-not $SkipBeforeEval) {
  Invoke-LocalPython scripts\infer_submit.py `
    --model_name_or_path $BaseModel `
    --adapter_path $StartAdapter `
    --test_file $ValidFile `
    --output_csv run_logs\valid_before_opd.csv `
    --raw_output run_logs\valid_before_opd_raw.jsonl `
    --prompt_mode $PromptMode `
    --self_consistency_k 1 `
    --temperature 0.0 `
    --max_new_tokens 192
  Invoke-LocalPython scripts\eval_local.py `
    --gold_file $ValidFile `
    --pred_csv run_logs\valid_before_opd.csv `
    --error_csv run_logs\errors_before_opd.csv `
    --metrics_json run_logs\metrics_before_opd.json
}

$CurrentAdapter = $StartAdapter
for ($Iter = 1; $Iter -le $Iterations; $Iter++) {
  Write-Host "[OPD] ===== iteration $Iter / $Iterations ====="
  $RolloutFile = "data\opd_rollouts_iter$Iter.jsonl"
  $PairFile = "data\opd_pairs_iter$Iter.jsonl"
  $StatsFile = "run_logs\opd_iter${Iter}_stats.json"
  $OutDir = "outputs\opd_dpo_iter$Iter"

  $RolloutArgs = @(
    "scripts\build_opd_rollouts.py",
    "--input", "data\train_split.json",
    "--output", $RolloutFile,
    "--model_name_or_path", $BaseModel,
    "--adapter_path", $CurrentAdapter,
    "--prompt_mode", $PromptMode,
    "--samples_per_question", "$Samples",
    "--temperature", "0.8",
    "--top_p", "0.95",
    "--max_new_tokens", "192",
    "--resume"
  )
  if ($Limit -gt 0) {
    $RolloutArgs += @("--limit", "$Limit")
  }
  Invoke-LocalPython @RolloutArgs

  $PairArgs = @(
    "scripts\build_opd_pairs.py",
    "--rollouts", $RolloutFile,
    "--output", $PairFile,
    "--stats_output", $StatsFile,
    "--teacher_mode", $TeacherMode,
    "--api_key_env", "$(if ($env:TEACHER_API_KEY_ENV) { $env:TEACHER_API_KEY_ENV } else { 'TEACHER_API_KEY' })"
  )
  if ($env:TEACHER_BASE_URL) {
    $PairArgs += @("--base_url", $env:TEACHER_BASE_URL)
  }
  if ($env:TEACHER_MODEL) {
    $PairArgs += @("--teacher_model", $env:TEACHER_MODEL)
  }
  if ($AllowGoldFallback) {
    $PairArgs += "--allow_gold_fallback"
  }
  Invoke-LocalPython @PairArgs

  Invoke-LocalPython scripts\train_opd_dpo_lora.py `
    --config configs\opd_dpo.json `
    --train_file $PairFile `
    --model_name_or_path $BaseModel `
    --sft_adapter_path $CurrentAdapter `
    --output_dir $OutDir `
    --gradient_checkpointing `
    --per_device_train_batch_size 1 `
    --gradient_accumulation_steps 8 `
    --max_length 512

  $CurrentAdapter = Join-Path $OutDir "final_adapter"
}

Invoke-LocalPython scripts\infer_submit.py `
  --model_name_or_path $BaseModel `
  --adapter_path $CurrentAdapter `
  --test_file $ValidFile `
  --output_csv "run_logs\valid_opd_iter$Iterations.csv" `
  --raw_output "run_logs\valid_opd_iter${Iterations}_raw.jsonl" `
  --prompt_mode $PromptMode `
  --self_consistency_k 1 `
  --temperature 0.0 `
  --max_new_tokens 192
Invoke-LocalPython scripts\eval_local.py `
  --gold_file $ValidFile `
  --pred_csv "run_logs\valid_opd_iter$Iterations.csv" `
  --error_csv "run_logs\errors_opd_iter$Iterations.csv" `
  --metrics_json "run_logs\metrics_opd_iter$Iterations.json"

if (-not $SkipFinalTest) {
  Invoke-LocalPython scripts\infer_submit.py `
    --model_name_or_path $BaseModel `
    --adapter_path $CurrentAdapter `
    --test_file data\test.json `
    --output_csv "submit_opd_iter$Iterations.csv" `
    --raw_output "run_logs\test_opd_iter${Iterations}_raw.jsonl" `
    --prompt_mode $PromptMode `
    --self_consistency_k 1 `
    --temperature 0.0 `
    --max_new_tokens 192
}

Invoke-LocalPython scripts\summarize_opd_experiment.py `
  --stats "run_logs\opd_iter${Iterations}_stats.json" `
  --before_metrics run_logs\metrics_before_opd.json `
  --after_metrics "run_logs\metrics_opd_iter$Iterations.json" `
  --before_valid_csv run_logs\valid_before_opd.csv `
  --after_valid_csv "run_logs\valid_opd_iter$Iterations.csv" `
  --output report\OPD_summary.md

Write-Host "[OPD] Done. Final adapter: $CurrentAdapter"
