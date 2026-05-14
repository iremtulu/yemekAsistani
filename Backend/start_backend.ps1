$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not (Test-Path ".\venv\Scripts\python.exe")) {
    python -m venv venv
}

& ".\venv\Scripts\python.exe" -m pip install -r requirements.txt

$env:BACKEND_HOST = if ($env:BACKEND_HOST) { $env:BACKEND_HOST } else { "0.0.0.0" }
$env:BACKEND_PORT = if ($env:BACKEND_PORT) { $env:BACKEND_PORT } else { "8000" }
$env:BACKEND_RELOAD = if ($env:BACKEND_RELOAD) { $env:BACKEND_RELOAD } else { "1" }

& ".\venv\Scripts\python.exe" main.py
