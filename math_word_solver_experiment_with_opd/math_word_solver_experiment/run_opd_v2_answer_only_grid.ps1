$ErrorActionPreference = "Stop"

$bash = Get-Command bash -ErrorAction SilentlyContinue
if (-not $bash) {
  throw "bash was not found. Run this script in Git Bash/WSL/Linux, or run bash run_opd_v2_answer_only_grid.sh directly on the GPU machine."
}

Set-Location $PSScriptRoot
& $bash.Source "run_opd_v2_answer_only_grid.sh"
