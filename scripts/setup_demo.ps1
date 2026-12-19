<#
.SYNOPSIS
  One-time setup helper for TenderAudit (offline Quick review + optional Full AI).
.DESCRIPTION
  Creates a repository-local .venv, installs minimal offline Quick review
  dependencies (requirements-quick.txt), installs frontend dependencies via npm ci,
  checks Tesseract OCR + language packs, and initializes the SQLite schema.
.PARAMETER FullAI
  Also install full optional AI/retrieval dependencies from requirements.txt.
#>
param(
    [switch]$FullAI
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

Write-Host "=== TenderAudit Setup ===" -ForegroundColor Cyan

# 1. Verify Python
$sysPy = Get-Command python -ErrorAction SilentlyContinue
if (-not $sysPy) {
    Write-Error "Python 3.11+ is required on PATH."
}
Write-Host "[OK] System Python: $(python --version)"

# 2. Create repository-local .venv if missing
$venvPy = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPy)) {
    Write-Host "Creating repository-local virtual environment (.venv)..."
    python -m venv (Join-Path $RepoRoot ".venv")
    if ($LASTEXITCODE -ne 0) { Write-Error "Failed to create .venv." }
}
Write-Host "[OK] Virtual environment: $venvPy"

# 3. Install Python dependencies
$reqFile = if ($FullAI) { "requirements.txt" } else { "requirements-quick.txt" }
Write-Host "Installing Python dependencies from $reqFile..."
& $venvPy -m pip install --upgrade pip -q
& $venvPy -m pip install -r (Join-Path $RepoRoot $reqFile)
if ($LASTEXITCODE -ne 0) { Write-Error "pip install failed for $reqFile." }
Write-Host "[OK] Python packages installed ($reqFile)"

# 4. Install frontend dependencies
$npm = Get-Command npm -ErrorAction SilentlyContinue
if (-not $npm) { Write-Error "Node.js / npm is required on PATH." }
Push-Location (Join-Path $RepoRoot "frontend")
try {
    npm ci
    if ($LASTEXITCODE -ne 0) { Write-Error "npm ci failed in frontend/." }
} finally {
    Pop-Location
}
Write-Host "[OK] Frontend dependencies installed"

# 5. Check Tesseract OCR
$tessCmd = $env:TESSERACT_CMD
if (-not $tessCmd) {
    $t = Get-Command tesseract -ErrorAction SilentlyContinue
    if ($t) { $tessCmd = $t.Source }
}
if (-not $tessCmd -and (Test-Path "C:\Program Files\Tesseract-OCR\tesseract.exe")) {
    $tessCmd = "C:\Program Files\Tesseract-OCR\tesseract.exe"
}
if ($tessCmd -and (Test-Path $tessCmd)) {
    $ver = (& $tessCmd --version | Select-Object -First 1)
    $langs = ((& $tessCmd --list-langs | Select-Object -Skip 1) -join ", ")
    Write-Host "[OK] Tesseract: $ver (langs: $langs)"
} else {
    Write-Warning "Tesseract CLI not found. Native PDFs and Excel BOQs will work; scanned PDFs require Tesseract-OCR."
}

# 6. Initialize SQLite database
$ErrorActionPreference = "Continue"
& $venvPy -m alembic upgrade head 2>&1 | Out-Null
$migOk = $LASTEXITCODE
$ErrorActionPreference = "Stop"
if ($migOk -ne 0) { Write-Error "Alembic migration failed." }
Write-Host "[OK] Database schema initialized"

Write-Host ""
Write-Host "Setup complete! Start TenderAudit with:" -ForegroundColor Green
Write-Host "  powershell -ExecutionPolicy Bypass -File scripts/start_demo.ps1 -Isolated"
