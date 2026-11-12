# Copy finished episodes to the Spark with scp, then have the Spark verify every SHA-256 before accepting them.
# Laptop originals are kept; a successful push writes <episode>\pushed.json with the Spark's verification result.
param([string]$Only = '')
$ErrorActionPreference = 'Stop'
$Repo = (Resolve-Path "$PSScriptRoot\..\..").Path; $Cfg = Get-Content "$Repo\bridge\config.json" -Raw | ConvertFrom-Json
$eps = $Cfg.laptop.episodes_dir -replace '%USERPROFILE%', $env:USERPROFILE
$inbox = $Cfg.spark.inbox; $results = @()
foreach ($d in Get-ChildItem $eps -Directory | Sort-Object Name) {
  if ($Only -and $d.Name -ne $Only) { continue }
  if (-not (Test-Path "$($d.FullName)\manifest.json") -or (Test-Path "$($d.FullName)\pushed.json")) { continue }
  $mb = [math]::Round(((Get-ChildItem $d.FullName -Recurse -File | Measure-Object Length -Sum).Sum) / 1MB, 1)
  $sw = [Diagnostics.Stopwatch]::StartNew()
  ssh -o BatchMode=yes spark "rm -rf '$inbox/$($d.Name).partial' && mkdir -p '$inbox'"
  scp -q -r -o BatchMode=yes $d.FullName "spark:$inbox/$($d.Name).partial"
  if ($LASTEXITCODE -ne 0) { throw "scp failed for $($d.Name)" }
  $secs = $sw.Elapsed.TotalSeconds
  $res = ssh -o BatchMode=yes spark "mv '$inbox/$($d.Name).partial' '$inbox/$($d.Name)' && python3 '$($Cfg.spark.repo)/bridge/spark/ingest.py' '$($d.Name)'"
  $j = $res | ConvertFrom-Json
  $j | Add-Member transfer_seconds ([math]::Round($secs, 1)); $j | Add-Member transfer_MB $mb; $j | Add-Member MBps ([math]::Round($mb / [math]::Max($secs, 0.001), 2))
  if ($j.ok) { $j | ConvertTo-Json -Depth 5 | Set-Content "$($d.FullName)\pushed.json" }
  $results += $j
}
$results | ConvertTo-Json -Depth 5
