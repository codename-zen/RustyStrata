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
  if (-not $Given) { $Given = Join-Path $Repo 'target\release\rustystrata.exe' }
  if (-not (Test-Path $Given -PathType Leaf)) {
    throw "rustystrata.exe was not found at $Given. Run 'cargo build --release --locked' in the repo, or pass -Exe PATH."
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

# The files of a model by the MODEL value of a profile: the program's flag for each, how to find it, and where it comes from.
function Get-ModelFiles([string]$Name) {
  $hf = 'https://huggingface.co'
  $qwen = "$hf/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main"
  $unsloth = "$hf/unsloth/Qwen4-35B-A3B-GGUF/resolve/main"
  $muse = "$hf/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF/resolve/main"
  $qwenRest = @(
    @{ Flag = '--ple'; What = 'word table'; Name = 'Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf'; Pattern = '*UD-IQ4_XS-00002-of-00002.gguf'
       Folder = "$unsloth/UD-IQ4_XS"; Size = 11520258240; Sha = '419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4' }
    @{ Flag = '--mmproj'; What = 'image input'; Name = 'mmproj-Qwen4-35B-A3B-BF16.gguf'; Pattern = 'mmproj*Qwen4*.gguf'
       Folder = $qwen; Size = 902822048; Sha = '93d26db1c905ea7fe0635cd85ff7622c477b94dc5d6fbe3f9926a14ad123d69a' }
  )
  $files = switch ($Name) {
    'GSQ-RCO-IQ3_S' {
      @{ Flag = '--model'; What = 'model'; Name = "Qwen4-35B-A3B-$Name-00001-of-00002.gguf"; Pattern = "*$Name-00001-of-00002.gguf"
         Folder = $qwen; Size = 16613949728; Sha = '4177fa7433d4f4d98a079d2520ae85316151ed883b2a2f2fd1ab05d18c2d73c6' }
      $qwenRest
    }
    'UD-IQ2_XXS' {
      @{ Flag = '--model'; What = 'model'; Name = "Qwen4-35B-A3B-$Name-00001-of-00002.gguf"; Pattern = "*$Name-00001-of-00002.gguf"
         Folder = "$unsloth/UD-IQ2_XXS"; Size = 11876524128; Sha = 'a3279790ac5ed52479275f9d7877f473f98261620541184d51a46d4414e2cc3b' }
      $qwenRest
    }
    'Muse-Glimmer-IQ3_XXS' {
      @{ Flag = '--model'; What = 'model'; Name = 'Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf'; Pattern = 'Muse-Glimmer*IQ3_XXS.gguf'
         Folder = $muse; Size = 12627774976; Sha = '744d7b43e7b256047920671588dc3e6ad6fb23b99f5cc68e512cfc856c620762' }
      @{ Flag = '--mmproj'; What = 'image input'; Name = 'mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf'; Pattern = 'mmproj*Muse-Glimmer*.gguf'
         Folder = $muse; Size = 2055298080; Sha = '8934867026bc5c3a34ae42a2fc56b122c30c4e3e8c6724c3ec5ab598371dc107' }
    }
    default { throw "The profile names an unknown model, $Name." }
  }
  foreach ($f in $files) { $f.Url = "$($f.Folder)/$($f.Name)"; $f }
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
