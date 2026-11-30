param([switch]$CpuOnly)
$ErrorActionPreference = "Stop"

function Invoke-Checked([string]$Program, [string[]]$Arguments) {
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Program exited with code $LASTEXITCODE."
    }
}

Push-Location $PSScriptRoot
try {
    $python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
    if (-not (Test-Path $python)) {
        Invoke-Checked "py" @("-3.11", "-m", "venv", ".venv")
    }
    $flavor = if ($CpuOnly) { "cpu" } else { "cu128" }
    Invoke-Checked $python @("-m", "pip", "install", "-r", "requirements.txt")
    Invoke-Checked $python @(
        "-m", "pip", "install", "torch==2.8.0+$flavor", "torchaudio==2.8.0+$flavor",
        "--index-url", "https://download.pytorch.org/whl/$flavor",
        "--extra-index-url", "https://pypi.org/simple"
    )
    Invoke-Checked $python @("-X", "utf8", "scripts/download.py")
} finally {
    Pop-Location
}
