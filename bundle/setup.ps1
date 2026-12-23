# Checks the program and the model files, and downloads missing files after you agree.
param([string]$Profile = '8gb', [string]$Models, [string]$Exe, [switch]$Verify)
. "$PSScriptRoot\common.ps1"
trap { Show-Problem $_; exit 1 }

$hf = 'https://huggingface.co'
# The model files by the MODEL value of a profile.
$modelFiles = @{
  'GSQ-RCO-IQ3_S' = @{ Folder = 'ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main'
     Size = 16613949728; Sha = '4177fa7433d4f4d98a079d2520ae85316151ed883b2a2f2fd1ab05d18c2d73c6' }
  'UD-IQ2_XXS' = @{ Folder = 'unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ2_XXS'
     Size = 11876524128; Sha = 'a3279790ac5ed52479275f9d7877f473f98261620541184d51a46d4414e2cc3b' }
}
$modelName = (Get-ProfileVars $Profile).MODEL
$model = $modelFiles[$modelName]
$modelFile = "$modelName-00001-of-00002.gguf"
$files = @(
  @{ Name = "Qwen4-35B-A3B-$modelFile"; Pattern = "*$modelFile"; What = 'model'
     Url = "$hf/$($model.Folder)/Qwen4-35B-A3B-$modelFile"; Size = $model.Size; Sha = $model.Sha }
  @{ Name = 'Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf'; Pattern = '*UD-IQ4_XS-00002-of-00002.gguf'; What = 'word table'
     Url = "$hf/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"
     Size = 11520258240; Sha = '419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4' }
  @{ Name = 'mmproj-Qwen4-35B-A3B-BF16.gguf'; Pattern = 'mmproj*.gguf'; What = 'image input'
     Url = "$hf/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-BF16.gguf"
     Size = 902822048; Sha = '93d26db1c905ea7fe0635cd85ff7622c477b94dc5d6fbe3f9926a14ad123d69a' }
)

$settings = Get-Settings
if (-not $Exe) { $Exe = $settings.exe }
$built = Join-Path $Repo 'target\release\rustingstrata.exe'
if (-not $Exe -and -not (Test-Path $built)) {
  if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) { throw 'Rust is not installed. Get it from https://rustup.rs, then run setup.ps1 again.' }
  if ((Read-Host 'The program is not built yet. Build it now? This takes several minutes (y/n)') -ne 'y') { throw 'Stopped. Nothing was changed.' }
  Push-Location $Repo
  # cargo writes its progress to stderr, which must not count as an error here.
  try { $ErrorActionPreference = 'Continue'; cargo build --release --locked } finally { $ErrorActionPreference = 'Stop'; Pop-Location }
  if ($LASTEXITCODE) { throw 'The build failed. See the messages above.' }
}
$program = Get-Exe $Exe

if (-not $Models) { $Models = $settings.models }
if (-not $Models) { $Models = Read-Host 'Folder for the model files' }
if (-not $Models) { throw 'No folder given.' }
New-Item -ItemType Directory -Force $Models | Out-Null
$Models = (Resolve-Path $Models).ProviderPath

function Test-Hash($File, [string]$Path) {
  Write-Host "Checking $($File.What) (SHA-256)..."
  (Get-FileHash $Path -Algorithm SHA256).Hash -eq $File.Sha
}

$missing = @()
foreach ($f in $files) {
  $have = @(Get-ChildItem (Join-Path $Models $f.Pattern) -File)
  if (-not $have) { $missing += $f; continue }
  Write-Host "Found $($f.What): $($have[0].Name)"
  if ($Verify -and -not (Test-Hash $f $have[0].FullName)) { Write-Warning "$($have[0].Name) is not the public file: its SHA-256 is different." }
}

if ($missing) {
  $left = 0
  Write-Host "`nMissing files:"
  foreach ($f in $missing) {
    $part = Get-Item (Join-Path $Models "$($f.Name).part") -ErrorAction SilentlyContinue
    $f.Left = $f.Size - $(if ($part) { $part.Length } else { 0 })
    $left += $f.Left
    Write-Host ('  {0,6:N1} GB  {1}: {2}' -f ($f.Left / 1e9), $f.What, $f.Url)
  }
  $free = ([IO.DriveInfo][IO.Path]::GetPathRoot($Models)).AvailableFreeSpace
  Write-Host ("Download: {0:N1} GB. Free on this drive: {1:N1} GB." -f ($left / 1e9), ($free / 1e9))
  if ($free -lt $left + 1e9) { throw 'Not enough disk space. Pass another folder with -Models.' }
  if ((Read-Host "Download into $Models? (y/n)") -ne 'y') { throw 'Stopped. Nothing was downloaded.' }
  foreach ($f in $missing) {
    $path = Join-Path $Models $f.Name
    if ($f.Left -gt 0) {
      curl.exe --fail --location --retry 5 --continue-at - --output "$path.part" $f.Url
      if ($LASTEXITCODE) { throw "The download of $($f.Name) stopped. Run setup.ps1 again to continue it." }
    }
    if (-not (Test-Hash $f "$path.part")) { Remove-Item "$path.part"; throw "$($f.Name) was damaged and is deleted. Run setup.ps1 again." }
    Move-Item "$path.part" $path
  }
}

@{ models = $Models; exe = $Exe } | ConvertTo-Json | Set-Content $SettingsFile -Encoding UTF8
Write-Host "`nReady: $program"
Write-Host "Next: bundle\start.ps1 -Profile $Profile"
