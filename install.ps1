# Installs the newest RustyStrata release for Windows x86_64 into %LOCALAPPDATA%\Programs\RustyStrata, adds that
# folder to the user PATH and makes a Start menu shortcut that opens the chat page. No admin rights needed.
#   irm https://raw.githubusercontent.com/codename-zen/RustyStrata/main/install.ps1 | iex
# Later updates: rustystrata update
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'  # the progress bar makes Invoke-WebRequest many times slower on PowerShell 5
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$dir = Join-Path $env:LOCALAPPDATA 'Programs\RustyStrata'
$exe = Join-Path $dir 'rustystrata.exe'
$url = 'https://github.com/codename-zen/RustyStrata/releases/latest/download/rustystrata-windows-x86_64.exe'
# GitHub answers 404 while there is no release.
try { $null = Invoke-WebRequest -UseBasicParsing -Method Head 'https://api.github.com/repos/codename-zen/RustyStrata/releases/latest' }
catch {
    if ([int]$_.Exception.Response.StatusCode -ne 404) { throw }
    throw 'RustyStrata has no release files yet. Nothing was installed. Build it from source: https://github.com/codename-zen/RustyStrata#install'
}
New-Item -ItemType Directory -Force $dir | Out-Null
Write-Host "downloading $url"
Invoke-WebRequest -UseBasicParsing $url -OutFile "$exe.new"
try { Move-Item -Force "$exe.new" $exe }
catch { throw "could not replace $exe (is rustystrata running? close it and run this again)" }
Write-Host "installed $(& $exe --version) to $exe"

$path = [Environment]::GetEnvironmentVariable('Path', 'User')
if (($path -split ';') -notcontains $dir) {
    [Environment]::SetEnvironmentVariable('Path', (($path, $dir) | Where-Object { $_ }) -join ';', 'User')
    $env:Path += ";$dir"
    Write-Host "added $dir to your PATH (new terminals see it)"
}

$lnk = Join-Path ([Environment]::GetFolderPath('Programs')) 'RustyStrata.lnk'
$s = (New-Object -ComObject WScript.Shell).CreateShortcut($lnk)
$s.TargetPath = $exe
$s.WorkingDirectory = $dir
$s.Description = 'RustyStrata chat page'
$s.Save()
Write-Host "Start menu: RustyStrata (opens the chat page in the browser; it downloads models)"
Write-Host ''
Write-Host 'Start:  rustystrata serve --gpu --open   (chat page in the browser)'
Write-Host '   or:  rustystrata interface            (a few questions in the terminal)'
Write-Host 'Update: rustystrata update'
