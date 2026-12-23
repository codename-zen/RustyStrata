$ErrorActionPreference = 'Stop'
$Repo = Split-Path $PSScriptRoot
$Local = Join-Path $PSScriptRoot 'local'
$SettingsFile = Join-Path $Local 'settings.json'
$KeyFile = Join-Path $Local 'api-key.txt'
$StateFile = Join-Path $Local 'server.json'
$LogFile = Join-Path $Local 'server.log'
New-Item -ItemType Directory -Force $Local | Out-Null

function Show-Problem($Problem) { Write-Host "ERROR: $($Problem.Exception.Message)" -ForegroundColor Red }

function Get-Settings {
  if (Test-Path $SettingsFile) { return Get-Content $SettingsFile -Raw | ConvertFrom-Json }
  [pscustomobject]@{ models = ''; exe = '' }
}

function Get-Exe([string]$Given) {
  if (-not $Given) { $Given = (Get-Settings).exe }
  if (-not $Given) { $Given = Join-Path $Repo 'target\release\rustingstrata.exe' }
  if (-not (Test-Path $Given -PathType Leaf)) {
    throw "rustingstrata.exe was not found at $Given. Run 'cargo build --release --locked' in the repo, or pass -Exe PATH."
  }
  (Resolve-Path $Given).ProviderPath
}

# The running server of this folder, or nothing.
function Get-Server {
  if (-not (Test-Path $StateFile)) { return }
  $state = Get-Content $StateFile -Raw | ConvertFrom-Json
  $p = Get-Process -Id $state.pid -ErrorAction SilentlyContinue
  if ($p -and $p.StartTime.Ticks -eq $state.started) { $state }
}

# The settings of a profile that are not flags of the program.
function Get-ProfileVars([string]$Name) {
  $file = Join-Path $PSScriptRoot "profiles\$Name.env"
  if (-not (Test-Path $file)) {
    $names = (Get-ChildItem "$PSScriptRoot\profiles\*.env").BaseName -join ', '
    throw "There is no profile '$Name'. Profiles: $names."
  }
  Get-Content $file -Raw | ConvertFrom-StringData
}

function Get-Key { (Get-Content $KeyFile -Raw).Trim() }

function New-KeyFile {
  if (Test-Path $KeyFile) { return }
  $bytes = New-Object byte[] 32
  $rng = [Security.Cryptography.RandomNumberGenerator]::Create()
  $rng.GetBytes($bytes)
  New-Item -ItemType File $KeyFile | Out-Null
  $me = [Security.Principal.WindowsIdentity]::GetCurrent().User.Value
  icacls $KeyFile /inheritance:r /grant:r "*${me}:F" | Out-Null
  if ($LASTEXITCODE) { Remove-Item $KeyFile; throw "Could not make $KeyFile private." }
  [IO.File]::WriteAllText($KeyFile, (($bytes | ForEach-Object { $_.ToString('x2') }) -join ''))
}

# Free memory in MB of the graphics card with the most memory, or nothing when Windows does not tell.
function Get-GpuFreeMB {
  $class = 'HKLM:\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}\0*'
  $total = Get-ItemProperty $class -ErrorAction SilentlyContinue |
    ForEach-Object { $_.'HardwareInformation.qwMemorySize' } | Where-Object { $_ } | Measure-Object -Maximum
  try {
    $used = (New-Object Diagnostics.PerformanceCounterCategory 'GPU Adapter Memory').GetInstanceNames() |
      ForEach-Object { (New-Object Diagnostics.PerformanceCounter 'GPU Adapter Memory', 'Dedicated Usage', $_, $true).NextValue() } |
      Measure-Object -Maximum
  } catch { return }
  if ($total.Count -and $used.Count) { [int](($total.Maximum - $used.Maximum) / 1MB) }
}
