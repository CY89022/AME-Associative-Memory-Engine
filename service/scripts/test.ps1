$ErrorActionPreference = 'Stop'
$workspaceRoot = Split-Path -Parent $PSScriptRoot
Push-Location $workspaceRoot
try {
    $env:AME_RUN_INTEGRATION='1'
    & '.\.venv\Scripts\python.exe' -m pytest -q
    if ($LASTEXITCODE -ne 0) { throw 'Tests failed.' }
    & '.\.venv\Scripts\ruff.exe' check ame tests migrations
    if ($LASTEXITCODE -ne 0) { throw 'Lint failed.' }
} finally { Pop-Location }
