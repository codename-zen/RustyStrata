# Light check without a model: the scripts parse, and the program accepts every profile.
param([string]$Exe)
. "$PSScriptRoot\common.ps1"
trap { Show-Problem $_; exit 1 }
$Exe = Get-Exe $Exe
foreach ($script in Get-ChildItem "$PSScriptRoot\*.ps1") {
  $errors = $null
  $null = [Management.Automation.Language.Parser]::ParseFile($script.FullName, [ref]$null, [ref]$errors)
  if ($errors) { throw "$($script.Name): $($errors[0].Message) (line $($errors[0].Extent.StartLineNumber))" }
}
foreach ($preset in Get-ChildItem "$PSScriptRoot\profiles\*.toml") {
  $vars = Get-Content ($preset.FullName -replace 'toml$', 'env') -Raw | ConvertFrom-StringData
  if ([int]$vars.GPU_FREE_MB -le [int]$vars.STRATA_EXPERT_MB) { throw "$($preset.BaseName).env: GPU_FREE_MB must be above STRATA_EXPERT_MB" }
  $null = Get-ModelFiles $vars.MODEL
  $ErrorActionPreference = 'Continue'
  $output = & $Exe serve --preset $preset.FullName --help 2>&1
  $ErrorActionPreference = 'Stop'
  if ($LASTEXITCODE) { throw "$($preset.Name): $($output | Select-Object -First 3)" }
}
Write-Host "PowerShell $($PSVersionTable.PSVersion): scripts and profiles are fine."
