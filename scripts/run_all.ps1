param(
    [string]$Python = "D:\ProgramFiles\miniconda3\envs\sklearn-env\python.exe",
    [switch]$SkipDownload
)
# Full reproducible pipeline. Run from the project root:
#   powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

if (-not (Test-Path $Python)) {
    throw "Python not found: $Python. Pass -Python <path-to-sklearn-env-python.exe>."
}

if (-not $SkipDownload) {
    Write-Host "[1/6] download data (GitHub/gh-proxy; ~1.5GB with Steps) ..."
    & $Python scripts/download_data.py --include-steps
} else {
    Write-Host "[1/6] download skipped"
}

Write-Host "[2/6] build dataset / features / split ..."
& $Python scripts/build_dataset.py --force-steps

Write-Host "[3/6] generate simulated health-app records ..."
& $Python scripts/generate_virtual_health.py

Write-Host "[4/6] train hand-written ridge + histogram GBDT ..."
& $Python scripts/train.py

Write-Host "[5/6] offline agent evaluation (same EnergyAgent.run entry) ..."
& $Python eval/run_eval.py

Write-Host "[6/6] unit / integration tests ..."
& $Python -m unittest discover -s tests -v

Write-Host ""
Write-Host "Done. Start the UI with:"
Write-Host "  & `"$Python`" app.py"
Write-Host "Then open http://127.0.0.1:8501"
