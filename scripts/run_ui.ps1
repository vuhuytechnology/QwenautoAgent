Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

$PythonExe = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $PythonExe)) {
    throw "Virtual environment python not found at $PythonExe"
}

$AppFile = Join-Path $ProjectRoot "frontend\app.py"
Write-Host "Starting Local Autonomous Computer Agent UI at http://127.0.0.1:8501 ..."
& $PythonExe -m streamlit run $AppFile --server.address 127.0.0.1 --server.port 8501
