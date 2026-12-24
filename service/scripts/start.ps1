param([switch]$Build)
$ErrorActionPreference = 'Stop'
$workspaceRoot = Split-Path -Parent $PSScriptRoot
if (!(Test-Path -LiteralPath (Join-Path $workspaceRoot '.env'))) {
    Copy-Item -LiteralPath (Join-Path $workspaceRoot '.env.example') -Destination (Join-Path $workspaceRoot '.env')
}
# BuildKit session headers can reject non-ASCII Windows paths. The junction changes no files.
$executionRoot = $workspaceRoot
if ($workspaceRoot -match '[^\x00-\x7F]') {
    $bytes = [Text.Encoding]::UTF8.GetBytes($workspaceRoot)
    $hash = [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($bytes)).Substring(0,12)
    $executionRoot = Join-Path $env:LOCALAPPDATA "ame-workspace-$hash"
    if (!(Test-Path -LiteralPath $executionRoot)) {
        New-Item -ItemType Junction -Path $executionRoot -Target $workspaceRoot | Out-Null
    } elseif ((Get-Item -LiteralPath $executionRoot).Target -ne $workspaceRoot) {
        throw 'Existing junction points to a different workspace.'
    }
}
Push-Location $executionRoot
try {
    if ($Build) { docker compose up -d --build } else { docker compose up -d }
    if ($LASTEXITCODE -ne 0) { throw 'Docker Compose startup failed.' }
    docker compose ps
} finally { Pop-Location }
