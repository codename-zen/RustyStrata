# Opens the monitor in its own window. Press q there to close it; the server keeps running.
param([string]$Exe)
. "$PSScriptRoot\common.ps1"
trap { Show-Problem $_; exit 1 }
$Exe = Get-Exe $Exe
$server = Get-Server
if (-not $server) { throw 'The server is not running. Start it with start.ps1.' }
Start-Process $Exe -ArgumentList 'monitor', '--url', "http://127.0.0.1:$($server.port)", '--api-key-file', "`"$KeyFile`""
