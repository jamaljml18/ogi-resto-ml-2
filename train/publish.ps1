[CmdletBinding()]
param([Parameter(Mandatory = $true)][string]$Artifact, [string]$Python = '')
. (Join-Path $PSScriptRoot 'common.ps1')
$artifactPath = (Resolve-Path -LiteralPath $Artifact -ErrorAction Stop).Path
Invoke-MlWorkflow -Python $Python -Arguments @('publish', '--artifact', $artifactPath)
