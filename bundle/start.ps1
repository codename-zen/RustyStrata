# Starts the server with a profile, waits until the model is loaded, and opens the monitor.
param(
  [string]$Profile = '8gb',
  [double]$GpuFreeGB,
  [int]$Port = 8080,
  [string]$Models,
  [string]$Exe,
  [switch]$NoMonitor,
  [switch]$Force
)
. "$PSScriptRoot\common.ps1"
trap { Show-Problem $_; exit 1 }

$vars = Get-ProfileVars $Profile
$preset = Join-Path $PSScriptRoot "profiles\$Profile.toml"

$running = Get-Server
if ($running) { throw "The server already runs on port $($running.port) (profile $($running.profile)). Stop it with stop.ps1 first." }
if (Get-NetTCPConnection -State Listen -LocalPort $Port -ErrorAction SilentlyContinue) {
  throw "Port $Port is in use by another program. Close it, or pass another one, for example -Port 8081."
}

$Exe = Get-Exe $Exe
if (-not $Models) { $Models = (Get-Settings).models }
if (-not $Models) { throw 'The model folder is not known. Run setup.ps1, or pass -Models FOLDER.' }
function Find-Model([string]$Pattern) {
  $found = @(Get-ChildItem (Join-Path $Models $Pattern) -File -ErrorAction SilentlyContinue)
  if ($found.Count -eq 0) { throw "No $Pattern in $Models. Run setup.ps1 -Profile $Profile to download it, or pass -Models FOLDER." }
  if ($found.Count -gt 1) { throw "More than one $Pattern in $Models. Keep one of them there." }
  $found[0].FullName
}
$modelArgs = Get-ModelFiles $vars.MODEL | ForEach-Object { $_.Flag; "`"$(Find-Model $_.Pattern)`"" }

$needMB = [int]$vars.GPU_FREE_MB
$expertMB = [int]$vars.STRATA_EXPERT_MB
if ($GpuFreeGB -and -not $expertMB) { throw "Profile $Profile keeps its whole model on the card: -GpuFreeGB does not apply to it." }
if ($GpuFreeGB) {
  $expertMB += [int]($GpuFreeGB * 1024) - $needMB
  $needMB = [int]($GpuFreeGB * 1024)
  if ($expertMB -lt 0) { throw "Profile $Profile cannot run in $GpuFreeGB GB: it needs $($needMB - $expertMB) MB without any experts on the card." }
}
$freeMB = Get-GpuFreeMB
if ($null -eq $freeMB) {
  Write-Warning "Windows does not tell the free GPU memory. This profile needs $needMB MB."
} elseif ($freeMB -lt $needMB) {
  $text = "Only $freeMB MB of GPU memory is free and this profile needs $needMB MB."
  if (-not $Force) { throw "$text Close programs that use the graphics card, use a smaller profile, or pass -Force to try anyway." }
  Write-Warning $text
}
$ramMB = [int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1KB)
if ($ramMB -lt [int]$vars.RAM_FREE_MB) {
  Write-Warning "Only $ramMB MB of RAM is free and this profile needs $($vars.RAM_FREE_MB) MB. It will be slow, because Windows must read parts of the model from the SSD again. Close other programs, or see bundle\README.md for a profile that needs less RAM."
}

New-KeyFile
$launch = @{ STRATA_API_KEY = Get-Key }
if ($expertMB) { $launch.STRATA_EXPERT_MB = "$expertMB" }
$vars.Keys | Where-Object { $_ -like 'STRATA_*' -and $_ -ne 'STRATA_EXPERT_MB' } | ForEach-Object { $launch[$_] = $vars[$_] }
$before = @{}
$launch.Keys | ForEach-Object { $before[$_] = [Environment]::GetEnvironmentVariable($_) }
try {
  $launch.Keys | ForEach-Object { [Environment]::SetEnvironmentVariable($_, $launch[$_]) }
  $p = Start-Process $Exe -WindowStyle Hidden -PassThru -RedirectStandardError $LogFile -RedirectStandardOutput "$LogFile.out" -ArgumentList (@(
    'serve', '--preset', "`"$preset`"", '--addr', "127.0.0.1:$Port") + $modelArgs)
} finally {
  $before.Keys | ForEach-Object { [Environment]::SetEnvironmentVariable($_, $before[$_]) }
}
$null = $p.Handle
@{ pid = $p.Id; started = $p.StartTime.Ticks; port = $Port; profile = $Profile } | ConvertTo-Json | Set-Content $StateFile

Write-Host "Loading the model (profile $Profile$(if ($expertMB) { ", $expertMB MB of experts on the card" }))..."
$deadline = (Get-Date).AddMinutes(10)
while ($true) {
  if ($p.HasExited) {
    Remove-Item $StateFile
    Get-Content $LogFile -Tail 15 | Write-Host
    throw "The server stopped while loading. The end of its log is above, the rest is in $LogFile."
  }
  try { if ((Invoke-RestMethod "http://127.0.0.1:$Port/health" -TimeoutSec 5).status -eq 'ok') { break } } catch { }
  if ((Get-Date) -gt $deadline) { throw "The model is still loading after 10 minutes. See $LogFile, or run stop.ps1." }
  Start-Sleep -Milliseconds 500
}

Write-Host "Ready.`n  OpenAI base URL:     http://127.0.0.1:$Port/v1`n  Anthropic base URL:  http://127.0.0.1:$Port`n  API key file:        $KeyFile"
if (-not $NoMonitor) { & "$PSScriptRoot\monitor.ps1" -Exe $Exe }
