# Setup Script for Local Autonomous Computer Agent (Windows PowerShell)
param(
    [switch]$SkipModelPull,
    [switch]$SkipPlaywright
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

Write-Host "=== Setting up Local Autonomous Computer Agent at $ProjectRoot ===" -ForegroundColor Cyan

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Warning "uv not found. Falling back to python -m venv."
    python -m venv "$ProjectRoot\.venv"
    & "$ProjectRoot\.venv\Scripts\pip.exe" install -e ".[dev]"
} else {
    Write-Host "Creating Python 3.12 virtual environment with uv..."
    uv venv --python 3.12 "$ProjectRoot\.venv"
    Write-Host "Installing editable package and dev dependencies..."
    uv pip install --python "$ProjectRoot\.venv\Scripts\python.exe" -e "$ProjectRoot[dev]"
}

if (-not $SkipPlaywright) {
    Write-Host "Installing Playwright Chromium..."
    & "$ProjectRoot\.venv\Scripts\python.exe" -m playwright install chromium
}

if (-not (Test-Path "$ProjectRoot\.env") -and (Test-Path "$ProjectRoot\.env.example")) {
    Copy-Item "$ProjectRoot\.env.example" "$ProjectRoot\.env"
    Write-Host "Created .env from .env.example"
}

if (-not $SkipModelPull -and (Get-Command ollama -ErrorAction SilentlyContinue)) {
    Write-Host "Pulling Ollama model qwen3.5:4b..."
    ollama pull qwen3.5:4b
}

Write-Host "Running environment doctor check..."
& "$ProjectRoot\.venv\Scripts\local-agent.exe" doctor
Write-Host "=== Setup complete ===" -ForegroundColor Green
