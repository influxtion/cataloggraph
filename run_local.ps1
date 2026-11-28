param([ValidateRange(1024,65535)][int]$Port = 8000)

$catalogGraphRoot = $PSScriptRoot
$catalogGraphPython = @(
    (Join-Path $catalogGraphRoot '.venv/Scripts/python.exe'),
    (Join-Path $catalogGraphRoot '.feasibility/venv/Scripts/python.exe')
) | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1

if (-not $catalogGraphPython) {
    throw 'No project Python environment found. Follow the installation commands in README.md first.'
}

Push-Location -LiteralPath $catalogGraphRoot
try {
    Write-Host "CatalogGraph explorer: http://127.0.0.1:$Port/explorer/"
    Write-Host 'Press Ctrl+C to stop the local service.'
    & $catalogGraphPython -m uvicorn cataloggraph.api:app --host 127.0.0.1 --port $Port
} finally {
    Pop-Location
}
