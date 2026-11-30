$ErrorActionPreference = "Stop"
$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    throw "Run setup.ps1 first."
}

Push-Location $PSScriptRoot
try {
    if ($args.Count -eq 0) {
        & $python -X utf8 -m app --ui
    } else {
        & $python -X utf8 -m app @args
    }
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
