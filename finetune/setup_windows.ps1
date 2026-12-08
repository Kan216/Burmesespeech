# One-time setup for fine-tuning Meta's MMS Burmese voice (facebook/mms-tts-mya) on your clips.
# Run from PowerShell:   powershell -ExecutionPolicy Bypass -File finetune\setup_windows.ps1
# Needs: Python 3.11 (python.org installer, "py" launcher), Git for Windows, an NVIDIA driver.
# Downloads about 3-4 GB (PyTorch with CUDA, the MMS checkpoint). Safe to run again.

. "$PSScriptRoot\env.ps1"

Write-Host "Work folder: $Work"

# --- GPU -------------------------------------------------------------------
$gpu = (& nvidia-smi --query-gpu=name,memory.total --format=csv,noheader) 2>$null
if (-not $gpu) { throw "nvidia-smi not found: install or update the NVIDIA driver first" }
Write-Host "GPU: $gpu"
# RTX 50-series (Blackwell) needs CUDA 12.8 builds of PyTorch.
if ($gpu -match "RTX 50|RTX PRO|B200|B100") {
    $TorchVer = "2.7.1"; $TorchIndex = "https://download.pytorch.org/whl/cu128"
} else {
    $TorchVer = "2.5.1"; $TorchIndex = "https://download.pytorch.org/whl/cu121"
}

# --- Python environment ----------------------------------------------------
if (-not (Test-Path $Py)) {
    Invoke-Checked "create Python 3.11 environment" { py -3.11 -m venv $Venv }
}
Invoke-Checked "upgrade pip" { & $Py -m pip install --upgrade pip }
Invoke-Checked "install PyTorch $TorchVer (CUDA)" { & $Py -m pip install "torch==$TorchVer" --index-url $TorchIndex }
Invoke-Checked "install training libraries" {
    & $Py -m pip install "transformers==4.46.3" "accelerate==1.1.1" "datasets[audio]==3.6.0" "pandas<3" `
        numba tensorboard matplotlib scipy librosa soundfile espeakng-loader huggingface_hub
}
Invoke-Checked "check CUDA" { & $Py -c "import torch; assert torch.cuda.is_available(), 'CUDA not available'; print('CUDA OK:', torch.cuda.get_device_name(0))" }

# --- training code (pinned) -------------------------------------------------
if (-not (Test-Path $Vits)) {
    Invoke-Checked "clone finetune-hf-vits" { git clone https://github.com/ylacombe/finetune-hf-vits $Vits }
}
Invoke-Checked "pin finetune-hf-vits" { git -C $Vits checkout -q $VitsCommit }
# Replace the Cython alignment (needs a C++ compiler) with the numba version.
Copy-Item (Join-Path $PSScriptRoot "monotonic_align_numba.py") (Join-Path $Vits "monotonic_align\__init__.py") -Force

if (-not (Test-Path $Uroman)) {
    Invoke-Checked "clone uroman" { git clone https://github.com/isi-nlp/uroman $Uroman }
}
Invoke-Checked "pin uroman" { git -C $Uroman checkout -q $UromanCommit }

# --- base model: MMS Burmese generator + its training discriminator ---------
if (-not (Test-Path (Join-Path $Base "config.json"))) {
    Push-Location $Vits
    try {
        Invoke-Checked "download and convert MMS Burmese (mya) checkpoint" {
            & $Py convert_original_discriminator_checkpoint.py --language_code mya --pytorch_dump_folder_path $Base
        }
    } finally { Pop-Location }
}

$tok = Get-Content (Join-Path $Base "tokenizer_config.json") -Raw | ConvertFrom-Json
if ($tok.is_uroman -and -not (Get-Command perl -ErrorAction SilentlyContinue)) {
    throw "The Burmese MMS model needs uroman, which needs perl. Install Git for Windows (it includes perl) and run this again."
}

Write-Host ""
Write-Host "Setup done. Next: powershell -ExecutionPolicy Bypass -File finetune\train.ps1" -ForegroundColor Green
