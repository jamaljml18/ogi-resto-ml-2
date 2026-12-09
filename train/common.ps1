Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$script:MlRoot = Split-Path -Parent $PSScriptRoot

function Find-MlPython {
    param([string]$Python)
    if ($Python) {
        $command = Get-Command $Python -ErrorAction Stop
        return $command.Source
    }
    foreach ($candidate in @((Join-Path $script:MlRoot '.venv/Scripts/python.exe'), (Join-Path $script:MlRoot '.venv/bin/python'))) {
        if (Test-Path -LiteralPath $candidate) { return $candidate }
    }
    return (Get-Command python -ErrorAction Stop).Source
}

function Invoke-MlWorkflow {
    param([string]$Python, [string[]]$Arguments)
    $executable = Find-MlPython -Python $Python
    & $executable -B (Join-Path $PSScriptRoot 'run_pipeline.py') @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Pipeline gagal (exit $LASTEXITCODE). Periksa pesan di atas; publikasi tidak dijalankan otomatis." }
}
