# Proves that the running server works: health, a reply, a tool call, an image, speed and peak memory.
. "$PSScriptRoot\common.ps1"
trap { Show-Problem $_; exit 1 }
$server = Get-Server
if (-not $server) { throw 'The server is not running. Start it with start.ps1.' }
$base = "http://127.0.0.1:$($server.port)"
$headers = @{ Authorization = "Bearer $(Get-Key)" }
$failed = 0

$gpu = [hashtable]::Synchronized(@{ Stop = $false; PeakMB = 0; Error = $null })
$sampler = [PowerShell]::Create().AddScript({
  param($Shared, $Id)
  try {
    $counters = (New-Object Diagnostics.PerformanceCounterCategory 'GPU Process Memory').GetInstanceNames() |
      Where-Object { $_ -like "pid_${Id}_*" } |
      ForEach-Object { New-Object Diagnostics.PerformanceCounter 'GPU Process Memory', 'Dedicated Usage', $_, $true }
    while (-not $Shared.Stop) {
      $sum = 0
      foreach ($c in $counters) { $sum += $c.NextValue() }
      if ($sum / 1MB -gt $Shared.PeakMB) { $Shared.PeakMB = $sum / 1MB }
      Start-Sleep -Milliseconds 50
    }
  } catch { $Shared.Error = "$_" }
}).AddArgument($gpu).AddArgument($server.pid)
$sampling = $sampler.BeginInvoke()

function Step([string]$Name, [scriptblock]$Test) {
  try { $text = & $Test; Write-Host ('{0,-12} ok      {1}' -f $Name, $text) -ForegroundColor Green }
  catch { $script:failed++; Write-Host ('{0,-12} FAILED  {1}' -f $Name, $_.Exception.Message) -ForegroundColor Red }
}

function Ask($Content, [int]$Tokens, $More = @{}) {
  $body = @{ messages = @(@{ role = 'user'; content = $Content }); max_tokens = $Tokens; temperature = 0; reasoning_effort = 'off' } + $More
  $json = $body | ConvertTo-Json -Depth 12
  (Invoke-RestMethod "$base/v1/chat/completions" -Method Post -Headers $headers -ContentType 'application/json' -Body $json -TimeoutSec 600).choices[0]
}

function New-TestImage {
  Add-Type -AssemblyName System.Drawing
  $image = New-Object Drawing.Bitmap 1024, 768
  $draw = [Drawing.Graphics]::FromImage($image)
  $draw.Clear([Drawing.Color]::White)
  $draw.DrawString('7315', (New-Object Drawing.Font 'Arial', 200), [Drawing.Brushes]::Black, 100, 200)
  $stream = New-Object IO.MemoryStream
  $image.Save($stream, [Drawing.Imaging.ImageFormat]::Png)
  $draw.Dispose(); $image.Dispose()
  [Convert]::ToBase64String($stream.ToArray())
}

try {
  Step 'Health' {
    $h = Invoke-RestMethod "$base/health" -TimeoutSec 10
    if ($h.status -ne 'ok') { throw "status $($h.status)" }
    "context $($h.max_context) tokens"
  }
  Step 'Reply' {
    $answer = (Ask 'What is 6 times 7? Reply with the number only.' 400).message.content
    if ($answer -notmatch '42') { throw "unexpected answer: $answer" }
    $answer.Trim()
  }
  Step 'Tool call' {
    $tool = @{ type = 'function'; function = @{ name = 'get_weather'; description = 'Get the weather in a city'
        parameters = @{ type = 'object'; properties = @{ city = @{ type = 'string' } }; required = @('city') } } }
    $call = (Ask 'What is the weather in Paris now? Use the tool.' 200 @{ tools = @($tool) }).message.tool_calls
    if (-not $call -or $call[0].function.name -ne 'get_weather' -or $call[0].function.arguments -notmatch 'Paris') { throw 'the model did not call the tool' }
    "$($call[0].function.name) $($call[0].function.arguments)"
  }
  Step 'Image' {
    $url = "data:image/png;base64,$(New-TestImage)"
    $answer = (Ask @(@{ type = 'text'; text = 'Which number is in the image? Reply with the number only.' }, @{ type = 'image_url'; image_url = @{ url = $url } }) 400).message.content
    if ($answer -notmatch '7315') { throw "unexpected answer: $answer" }
    "read $($answer.Trim())"
  }
  Step 'Speed' {
    $null = Ask "[$(Get-Random)] Write a Python LRU cache class with tests." 400
    $last = (Invoke-RestMethod "$base/api/stats" -Headers $headers -TimeoutSec 10).recent[-1]
    'writes {0:N1} tokens/s, first token after {1:N2} s' -f ($last.completion_tokens * 1000 / $last.decode_ms), ($last.prefill_ms / 1000)
  }
} finally {
  $gpu.Stop = $true
  $null = $sampler.EndInvoke($sampling)
  $sampler.Dispose()
}
Step 'GPU memory' {
  if ($gpu.Error -or -not $gpu.PeakMB) { throw "Windows gave no reading. $($gpu.Error)" }
  'peak {0:N0} MB in this check' -f $gpu.PeakMB
}
Step 'RAM' { 'peak {0:N1} GB since the start, model file pages included' -f ((Get-Process -Id $server.pid).PeakWorkingSet64 / 1GB) }
if ($failed) { throw "$failed checks failed. The server log is $LogFile." }
Write-Host 'Everything works.'
