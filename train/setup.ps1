[CmdletBinding()]
param([string]$Python = '', [string]$PythonVersion = '3.10')
. (Join-Path $PSScriptRoot 'common.ps1')
$venvPython = Join-Path $script:MlRoot '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $venvPython)) {
    if ($Python) {
        & $Python -m venv (Join-Path $script:MlRoot '.venv')
    } else {
        & py "-$PythonVersion" -m venv (Join-Path $script:MlRoot '.venv')
    }
    if ($LASTEXITCODE -ne 0) { throw 'Gagal membuat .venv. Pasang Python 3.10 atau 3.11, lalu ulangi setup.' }
}
& $venvPython -m pip install -r (Join-Path $script:MlRoot 'requirements.txt')
if ($LASTEXITCODE -ne 0) { throw 'Instalasi dependency gagal. Selesaikan sebelum training.' }
Write-Host 'Setup selesai. Periksa ml/.env, lalu jalankan train/train.ps1.'
