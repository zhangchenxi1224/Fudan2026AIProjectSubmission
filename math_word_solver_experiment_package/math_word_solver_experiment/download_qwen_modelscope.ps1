param(
  [string]$OutputDir = "models\Qwen2.5-0.5B-Instruct"
)

$ErrorActionPreference = "Stop"

$TargetDir = Join-Path $PSScriptRoot $OutputDir
New-Item -ItemType Directory -Force -Path $TargetDir | Out-Null

$Files = @(
  "config.json",
  "configuration.json",
  "generation_config.json",
  "merges.txt",
  "model.safetensors",
  "tokenizer.json",
  "tokenizer_config.json",
  "vocab.json"
)

foreach ($File in $Files) {
  $Url = "https://www.modelscope.cn/models/Qwen/Qwen2.5-0.5B-Instruct/resolve/master/$File"
  $Out = Join-Path $TargetDir $File
  Write-Host "Downloading $File"
  curl.exe -L --retry 5 --retry-delay 2 -C - -o $Out $Url
  if ($LASTEXITCODE -ne 0) {
    throw "curl failed for $File with exit code $LASTEXITCODE"
  }
}

Get-ChildItem -LiteralPath $TargetDir | Select-Object Name,Length
