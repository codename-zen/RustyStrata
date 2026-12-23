# Checks the program and the model files, and downloads missing files after you agree.
param([string]$Profile = '8gb', [string]$Models, [string]$Exe, [switch]$Verify)
. "$PSScriptRoot\common.ps1"
trap { Show-Problem $_; exit 1 }

$files = Get-ModelFiles (Get-ProfileVars $Profile).MODEL

$settings = Get-Settings
if (-not $Exe) { $Exe = $settings.exe }
$built = Join-Path $Repo 'target\release\rustystrata.exe'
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
