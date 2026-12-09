[CmdletBinding()]
param(
    [ValidateSet('supabase','synthetic')][string]$Source = 'supabase',
    [ValidateSet('item_cf','implicit_als')][string]$Model = 'item_cf',
    [ValidateRange(1,36500)][int]$Days = 90,
    [ValidateRange(1,1000)][int]$K = 5,
    [ValidateRange(1,1000)][int]$TopK = 6,
    [string]$OutputDir = '',
    [string]$Python = '',
    [switch]$SkipTests
)
. (Join-Path $PSScriptRoot 'common.ps1')
$pipelineArgs = @('train', '--source', $Source, '--model', $Model, '--days', "$Days", '--k', "$K", '--top-k', "$TopK")
if ($OutputDir) { $pipelineArgs += @('--output-dir', $OutputDir) }

if ($SkipTests) { $pipelineArgs += '--skip-tests' }
Invoke-MlWorkflow -Python $Python -Arguments $pipelineArgs
