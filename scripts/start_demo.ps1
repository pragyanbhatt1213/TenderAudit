<#
.SYNOPSIS
  Verified local startup preflight and launcher for TenderAudit (Windows PowerShell).
.DESCRIPTION
  Explicitly selects the repository-local .venv\Scripts\python.exe when present
  (or falls back to PATH python), checks backend imports, Node dependencies,
  and Tesseract OCR, runs Alembic migrations, and launches backend + frontend.
.PARAMETER Isolated
  Use a temporary isolated SQLite database under $env:TEMP for clean demo rehearsals.
.PARAMETER CheckOnly
  Run preflight checks and exit without starting servers.
#>
param(
    [switch]$Isolated,
    [switch]$CheckOnly
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

Write-Host "=== TenderAudit Demo Preflight ===" -ForegroundColor Cyan

# 1. Select repository-local .venv\Scripts\python.exe if available
$venvPy = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$pythonExe = if (Test-Path $venvPy) {
    $venvPy
} else {
    $sysPy = Get-Command python -ErrorAction SilentlyContinue
    if (-not $sysPy) {
        Write-Error "Python not found. Run scripts/setup_demo.ps1 first."
    }
    $sysPy.Source
}
Write-Host "[OK] Python interpreter: $pythonExe ($(& $pythonExe --version))"

$ErrorActionPreference = "Continue"
& $pythonExe -c "import fastapi, uvicorn, sqlalchemy, alembic, pymupdf, openpyxl, pytesseract, pydantic" 2>&1 | Out-Null
$pyOk = $LASTEXITCODE
$ErrorActionPreference = "Stop"
if ($pyOk -ne 0) {
    Write-Error "Missing required Python dependencies in $pythonExe. Run: powershell -ExecutionPolicy Bypass -File scripts/setup_demo.ps1"
}
Write-Host "[OK] Backend Python imports verified"

# 2. Node / frontend dependencies
$npm = Get-Command npm -ErrorAction SilentlyContinue
if (-not $npm) {
    Write-Error "npm not found on PATH. Install Node.js 20+ and retry."
}
if (-not (Test-Path (Join-Path $RepoRoot "frontend\node_modules"))) {
    Write-Error "frontend/node_modules missing. Run: powershell -ExecutionPolicy Bypass -File scripts/setup_demo.ps1"
}
Write-Host "[OK] Frontend dependencies verified"

# 3. Unified Tesseract OCR discovery (env -> PATH -> C:\Program Files\Tesseract-OCR)
$tessCmd = $env:TESSERACT_CMD
if (-not $tessCmd) {
    $tess = Get-Command tesseract -ErrorAction SilentlyContinue
    if ($tess) { $tessCmd = $tess.Source }
}
if (-not $tessCmd -and (Test-Path "C:\Program Files\Tesseract-OCR\tesseract.exe")) {
    $tessCmd = "C:\Program Files\Tesseract-OCR\tesseract.exe"
}
if ($tessCmd -and (Test-Path $tessCmd)) {
    $tessVer = (& $tessCmd --version | Select-Object -First 1)
    $tessLangs = ((& $tessCmd --list-langs | Select-Object -Skip 1) -join ", ")
    Write-Host "[OK] Tesseract: $tessVer ($tessCmd) | Languages: $tessLangs"
} else {
    Write-Warning "Tesseract CLI not found. Native PDFs/XLSX work; scanned OCR (78.pdf) requires Tesseract-OCR."
}

# 4. Database selection & Alembic migration
if ($Isolated) {
    $env:TENDERAUDIT_DB = Join-Path $env:TEMP "tenderaudit_demo_rehearsal.db"
    Write-Host "[INFO] Isolated rehearsal DB: $env:TENDERAUDIT_DB" -ForegroundColor Yellow
} else {
    Write-Host "[INFO] Using configured DB (default: data/tenderaudit.db)"
}

$ErrorActionPreference = "Continue"
& $pythonExe -m alembic upgrade head 2>&1 | Out-Null
$migOk = $LASTEXITCODE
$ErrorActionPreference = "Stop"
if ($migOk -ne 0) {
    Write-Error "Alembic migration failed. Check TENDERAUDIT_DB permissions and alembic.ini."
}
Write-Host "[OK] Database schema up to date"

if ($CheckOnly) {
    Write-Host "Preflight complete (CheckOnly)." -ForegroundColor Green
    exit 0
}

Write-Host ""
Write-Host "Starting Backend (http://127.0.0.1:8000) and Frontend (http://localhost:5173)..." -ForegroundColor Green
Write-Host "Press Ctrl+C in each window or close the spawned terminals to stop."

$backendCmd = "Set-Location '$RepoRoot'; " + $(if ($Isolated) { "`$env:TENDERAUDIT_DB='$($env:TENDERAUDIT_DB)'; " } else { "" }) + "& '$pythonExe' -m uvicorn api.main:app --host 127.0.0.1 --port 8000"
$frontendCmd = "Set-Location '$RepoRoot\frontend'; npm run dev"

Start-Process powershell -ArgumentList "-NoExit", "-Command", $backendCmd
Start-Process powershell -ArgumentList "-NoExit", "-Command", $frontendCmd
