# Speak Burmese text with your fine-tuned voice.
#   powershell -ExecutionPolicy Bypass -File finetune\speak.ps1 -TextFile hello.txt -OutFile hello.wav
# hello.txt is UTF-8 Burmese text (a file avoids console code-page problems with Burmese script).
# -Text "..." also works when your console shows Burmese correctly.
# Add -Model "<work>\mms_mya_base" to hear the original MMS voice for comparison.
param(
    [string]$Text = "",
    [string]$TextFile = "",
    [string]$OutFile = "output.wav",
    [string]$Model = ""
)

. "$PSScriptRoot\env.ps1"
if (-not $Model) { $Model = $Out }
if ($TextFile) {
    Invoke-Checked "speak" { & $Py (Join-Path $PSScriptRoot "tools.py") speak --model $Model --text-file $TextFile --out $OutFile }
} elseif ($Text) {
    Invoke-Checked "speak" { & $Py (Join-Path $PSScriptRoot "tools.py") speak --model $Model --text $Text --out $OutFile }
} else {
    throw "give -TextFile or -Text"
}
