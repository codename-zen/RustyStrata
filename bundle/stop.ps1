# Stops the server that start.ps1 started.
. "$PSScriptRoot\common.ps1"
trap { Show-Problem $_; exit 1 }
$server = Get-Server
if ($server) {
  $p = Get-Process -Id $server.pid
  Stop-Process $p
  if (-not $p.WaitForExit(15000)) { throw "The server (PID $($server.pid)) did not stop." }
  Write-Host 'Stopped.'
} else { Write-Host 'Not running.' }
Remove-Item $StateFile -ErrorAction SilentlyContinue
