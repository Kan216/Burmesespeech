# Build the 16 kHz dataset from data\raw + data\dataset\segments.csv, check the text, fine-tune.
# Run from PowerShell:   powershell -ExecutionPolicy Bypass -File finetune\train.ps1
# Progress:              <work>\mms_venv\Scripts\tensorboard --logdir "<work>\mms_mya_finetuned"

. "$PSScriptRoot\env.ps1"

if (-not (Test-Path (Join-Path $Base "config.json"))) { throw "run finetune\setup_windows.ps1 first" }

if (Test-Path $Dataset) { Remove-Item $Dataset -Recurse -Force }
Invoke-Checked "build dataset" { & $Py (Join-Path $PSScriptRoot "make_dataset.py") --out $Dataset }
Invoke-Checked "check text against the MMS vocabulary" {
    & $Py (Join-Path $PSScriptRoot "tools.py") check-vocab --base $Base --dataset $Dataset
}

$Config = Join-Path $Work "finetune_mms_mya.json"
Invoke-Checked "write training config" {
    & $Py (Join-Path $PSScriptRoot "tools.py") write-config --base $Base --dataset $Dataset --out $Out --config $Config
}

Push-Location $Vits
try {
    Invoke-Checked "fine-tune (about 20-60 min, depending on the GPU)" {
        & $Py -m accelerate.commands.launch --num_processes 1 --mixed_precision fp16 run_vits_finetuning.py $Config
    }
} finally { Pop-Location }

Write-Host ""
Write-Host "Done. Put Burmese text in a UTF-8 file (e.g. hello.txt) and run:" -ForegroundColor Green
Write-Host "  powershell -ExecutionPolicy Bypass -File finetune\speak.ps1 -TextFile hello.txt -OutFile hello.wav" -ForegroundColor Green
