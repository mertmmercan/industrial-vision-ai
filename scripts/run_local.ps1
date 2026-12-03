# Starts the API and the dashboard locally (development), each in its own window.
# Usage (from the project root):  powershell -ExecutionPolicy Bypass -File scripts\run_local.ps1
# Reads .env as plain KEY=VALUE lines (nothing is executed). Services bind to 127.0.0.1 only.

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$python = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) { throw ".venv not found. Create it first (see README)." }
if (-not (Test-Path ".env")) { throw ".env not found. Copy .env.example to .env and fill it in." }

$vars = @{}
foreach ($line in Get-Content ".env" -Encoding UTF8) {
    $t = $line.Trim()
    if ($t -eq "" -or $t.StartsWith("#")) { continue }
    $i = $t.IndexOf("=")
    if ($i -lt 1) { continue }
    $name = $t.Substring(0, $i).Trim()
    if ($name -notmatch '^IVA_[A-Z_]+$') { continue }   # only our own variables
    $vars[$name] = $t.Substring($i + 1).Trim()
}
foreach ($k in $vars.Keys) { Set-Item -Path "Env:$k" -Value $vars[$k] }

# Child processes inherit these environment variables; nothing secret is put on the command line.
Start-Process -FilePath $python -WorkingDirectory $root -ArgumentList @(
    "-m", "uvicorn", "api.main:create_app", "--factory",
    "--host", "127.0.0.1", "--port", "8000", "--no-server-header"
)
Start-Process -FilePath $python -WorkingDirectory $root -ArgumentList @(
    "-m", "streamlit", "run", "dashboard/app.py", "--server.address", "127.0.0.1", "--server.port", "8501"
)

Write-Host "API:   http://127.0.0.1:8000  (docs: /docs in development)"
Write-Host "Panel: http://127.0.0.1:8501  (password: IVA_DASHBOARD_PASSWORD in .env)"
Write-Host "The API loads the models first; the panel works once the API window shows 'pipeline ready'."
