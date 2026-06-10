param(
  [string]$BasePython = "python",
  [string]$TorchWheel = "wheels\torch-2.8.0+cu128-cp313-cp313-win_amd64.whl",
  [string]$FallbackTorchWheel = "D:\2026AritificialIntelligence\Final\math_word_solver_experiment_package\math_word_solver_experiment\wheels\torch-2.8.0+cu128-cp313-cp313-win_amd64.whl"
)

$ErrorActionPreference = "Stop"

$VenvDir = Join-Path $PSScriptRoot ".venv-gpu"
$Python = Join-Path $VenvDir "Scripts\python.exe"
$TorchWheelPath = Join-Path $PSScriptRoot $TorchWheel

if (-not (Test-Path $Python)) {
  & $BasePython -m venv $VenvDir
  if ($LASTEXITCODE -ne 0) {
    throw "Failed to create venv with ${BasePython}"
  }
}

& $Python -m pip install --upgrade pip -i https://mirrors.aliyun.com/pypi/simple/
if ($LASTEXITCODE -ne 0) {
  throw "Failed to upgrade pip"
}

if (-not (Test-Path $TorchWheelPath)) {
  if (Test-Path $FallbackTorchWheel) {
    $TorchWheelPath = $FallbackTorchWheel
  } else {
    New-Item -ItemType Directory -Force -Path (Split-Path $TorchWheelPath -Parent) | Out-Null
    $Url = "https://mirrors.aliyun.com/pytorch-wheels/cu128/torch-2.8.0%2Bcu128-cp313-cp313-win_amd64.whl"
    curl.exe -L --retry 5 --retry-delay 2 -C - -o $TorchWheelPath $Url
    if ($LASTEXITCODE -ne 0) {
      throw "Failed to download CUDA torch wheel"
    }
  }
}

& $Python -m pip install $TorchWheelPath -i https://mirrors.aliyun.com/pypi/simple/
if ($LASTEXITCODE -ne 0) {
  throw "Failed to install CUDA torch wheel"
}

& $Python -m pip install -r (Join-Path $PSScriptRoot "requirements-gpu-local-nomodelscope.txt") -i https://mirrors.aliyun.com/pypi/simple/
if ($LASTEXITCODE -ne 0) {
  throw "Failed to install training dependencies"
}

& $Python -m pip check
if ($LASTEXITCODE -ne 0) {
  throw "pip check failed"
}

& $Python -c "import torch; print('torch', torch.__version__); print('cuda', torch.cuda.is_available()); print('device', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"
if ($LASTEXITCODE -ne 0) {
  throw "CUDA verification failed"
}
