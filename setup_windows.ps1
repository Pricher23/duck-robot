$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

Write-Host "== 1. Python 3.11 ==" -ForegroundColor Cyan
$hasPython311 = $false
try { py -3.11 --version | Out-Null; $hasPython311 = ($LASTEXITCODE -eq 0) } catch { $hasPython311 = $false }
if (-not $hasPython311) {
    Write-Host "Python 3.11 not found - installing with winget (accept the prompts)..."
    winget install --id Python.Python.3.11 -e --source winget
    Write-Host "Close and reopen PowerShell, then run this script again." -ForegroundColor Yellow
    exit 1
}
py -3.11 --version

Write-Host "== 2. virtual environment + packages ==" -ForegroundColor Cyan
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    py -3.11 -m venv .venv
}
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

Write-Host "== 3. MediaPipe models ==" -ForegroundColor Cyan
.\.venv\Scripts\python.exe duck_vision\download_models.py

Write-Host "== 4. unit tests ==" -ForegroundColor Cyan
Push-Location duck_vision
..\.venv\Scripts\python.exe -m pytest -q tests
Pop-Location

Write-Host ""
Write-Host "Done. Next:" -ForegroundColor Green
Write-Host "  cd duck_vision"
Write-Host "  ..\.venv\Scripts\python.exe main.py --mode dry_run            (webcam, no robot)"
Write-Host "  ..\.venv\Scripts\python.exe main.py --mode local              (webcam + Arduino on USB)"
Write-Host "Arduino on USB not found? Install the CH340 driver (see README -> Troubleshooting)."
