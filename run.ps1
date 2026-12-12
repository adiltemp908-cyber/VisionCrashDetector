param([Parameter(ValueFromRemainingArguments=$true)][string[]]$Arguments)
$ErrorActionPreference = 'Stop'
$project = $PSScriptRoot
$env:TEMP = Join-Path $project '.cache/tmp'
$env:TMP = $env:TEMP
$env:PIP_CACHE_DIR = Join-Path $project '.cache/pip'
$env:PYTHONDONTWRITEBYTECODE = '1'
New-Item -ItemType Directory -Force $env:TEMP | Out-Null
$python = Join-Path $project '.venv/Scripts/python.exe'
Push-Location $project
try {
    if ($Arguments[0] -eq 'setup') {
        if (-not (Test-Path $python)) {
            python -B -m venv .venv
            if ($LASTEXITCODE) { exit $LASTEXITCODE }
        }
        & $python -m pip install --disable-pip-version-check 'torch==2.9.1+cu126' --index-url https://download.pytorch.org/whl/cu126
        if ($LASTEXITCODE) { exit $LASTEXITCODE }
        & $python -m pip install --disable-pip-version-check -r requirements.txt
    } elseif ($Arguments[0] -eq 'fetch') {
        & $python -B fetch.py @($Arguments | Select-Object -Skip 1)
    } else {
        & $python -B -m crashdetector @Arguments
    }
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
