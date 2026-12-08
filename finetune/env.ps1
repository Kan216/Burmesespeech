# Shared paths and environment for the MMS Burmese fine-tune.
# Dot-sourced by setup_windows.ps1, train.ps1 and speak.ps1. Folder layout:
#   <work>\burmesespeech        this repository   (e.g. D:\ai workflow\burmesespeech)
#   <work>\mms_venv             Python environment
#   <work>\finetune-hf-vits     training code (pinned commit)
#   <work>\uroman               romaniser, only used if the model asks for it
#   <work>\mms_mya_base         Burmese MMS model + discriminator, ready to fine-tune
#   <work>\mms_mya_dataset      your clips at 16 kHz + metadata.csv
#   <work>\mms_mya_finetuned    the result

$ErrorActionPreference = "Stop"
$Repo    = Split-Path -Parent $PSScriptRoot
$Work    = Split-Path -Parent $Repo
$Venv    = Join-Path $Work "mms_venv"
$Py      = Join-Path $Venv "Scripts\python.exe"
$Vits    = Join-Path $Work "finetune-hf-vits"
$Uroman  = Join-Path $Work "uroman"
$Base    = Join-Path $Work "mms_mya_base"
$Dataset = Join-Path $Work "mms_mya_dataset"
$Out     = Join-Path $Work "mms_mya_finetuned"

$VitsCommit   = "6f3f51f4d667f5c3eef89484d151ffd39d2c2b89"
$UromanCommit = "b3f03256b9dd54a6f9b21e1aeb50dd2d668ae824"  # last version with bin\uroman.pl

$env:UROMAN = $Uroman
# The MMS discriminator checkpoint is an older full pickle; torch >= 2.6 refuses it by default.
$env:TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD = "1"
$env:PYTHONUTF8 = "1"

# uroman is a perl script; Git for Windows ships perl.
if (-not (Get-Command perl -ErrorAction SilentlyContinue)) {
    foreach ($p in @("$env:ProgramFiles\Git\usr\bin", "${env:ProgramFiles(x86)}\Git\usr\bin")) {
        if (Test-Path (Join-Path $p "perl.exe")) { $env:PATH = "$env:PATH;$p"; break }
    }
}

function Invoke-Checked {
    param([string]$What, [scriptblock]$Block)
    Write-Host "==> $What" -ForegroundColor Cyan
    & $Block
    if ($LASTEXITCODE -ne 0) { throw "$What failed (exit code $LASTEXITCODE)" }
}
