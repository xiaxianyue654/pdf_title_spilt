param(
    [string]$VenvPath = ".venv-ml",
    [string]$PythonExe = "python",
    [string]$TorchIndexUrl = "https://download.pytorch.org/whl/cu126"
)

$ErrorActionPreference = "Stop"

function Step($Message) {
    Write-Host ""
    Write-Host "==> $Message" -ForegroundColor Cyan
}

Step "Checking Python"
$pythonVersion = & $PythonExe --version
Write-Host $pythonVersion

Step "Checking NVIDIA GPU"
& nvidia-smi

Step "Creating virtual environment at $VenvPath"
& $PythonExe -m venv $VenvPath

$venvPython = Join-Path $VenvPath "Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    throw "Virtual environment python not found: $venvPython"
}

Step "Upgrading pip tooling"
& $venvPython -m pip install --upgrade pip setuptools wheel

Step "Installing GPU PyTorch from $TorchIndexUrl"
& $venvPython -m pip install torch torchvision torchaudio --index-url $TorchIndexUrl

Step "Installing Transformers stack"
& $venvPython -m pip install transformers accelerate safetensors sentencepiece

Step "Verifying torch + transformers + GPU visibility"
@'
import json
import sys

import torch
import transformers

result = {
    "python": sys.version.split()[0],
    "torch": torch.__version__,
    "torch_cuda_build": torch.version.cuda,
    "transformers": transformers.__version__,
    "cuda_available": torch.cuda.is_available(),
    "device_count": torch.cuda.device_count(),
}

if torch.cuda.is_available():
    result["current_device"] = torch.cuda.current_device()
    result["device_name"] = torch.cuda.get_device_name(torch.cuda.current_device())

print(json.dumps(result, ensure_ascii=False, indent=2))

if not torch.cuda.is_available():
    raise SystemExit("torch.cuda.is_available() returned False")
'@ | & $venvPython -

Step "Done"
Write-Host "Activate with: $VenvPath\Scripts\Activate.ps1" -ForegroundColor Green
