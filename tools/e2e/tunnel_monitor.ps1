# In-run monitor of the SAM 3 tunnel listeners. Started by run_cafe.ps1 next to the host; polls every 2 s until the host exits and
# logs each drop / restore with wall time and the host's sim time as run events (<Run>\live\tunnel_events.jsonl), then a summary.
param([Parameter(Mandatory=$true)][string]$Run, [Parameter(Mandatory=$true)][int]$HostPid, [int[]]$Ports = @(18741, 18742, 8012),
      [string]$SupervisorDir = "C:\Users\Dhruv\robotics\cafe\sam3_tunnel")
$ErrorActionPreference = "Continue"
$out = "$Run\live\tunnel_events.jsonl"
function SimT { foreach ($ex in "go2_customer", "station", "g1") { try { return (Get-Content "$Run\live\$ex\ready.json" -Raw -Encoding utf8 | ConvertFrom-Json).sim_t } catch {} }; return $null }
function Ev([string]$kind, [hashtable]$extra) {
  $o = [ordered]@{ kind = $kind; wall = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds() / 1000.0; sim_t = (SimT) }
  if ($extra) { foreach ($k in $extra.Keys) { $o[$k] = $extra[$k] } }
  Add-Content -Path $out -Value ($o | ConvertTo-Json -Compress) -Encoding utf8
}
$t0 = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds() / 1000.0
$state = @{}; $downSince = @{}; $drops = 0; $downTotal = 0.0
foreach ($p in $Ports) { $state[$p] = [bool](Get-NetTCPConnection -LocalPort $p -State Listen -ErrorAction SilentlyContinue) }
Ev "tunnel_monitor_start" @{ ports = ($Ports -join ","); listening = (($Ports | ForEach-Object { "$($_)=$($state[$_])" }) -join ",") }
while (Get-Process -Id $HostPid -ErrorAction SilentlyContinue) {
  Start-Sleep -Seconds 2
  foreach ($p in $Ports) {
    $now = [bool](Get-NetTCPConnection -LocalPort $p -State Listen -ErrorAction SilentlyContinue)
    if ($state[$p] -and -not $now) { $drops++; $downSince[$p] = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds() / 1000.0; Ev "sam3_tunnel_drop" @{ port = $p } }
    elseif (-not $state[$p] -and $now) {
      $d = if ($downSince[$p]) { [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds() / 1000.0 - $downSince[$p] } else { $null }
      if ($d) { $downTotal += $d }
      Ev "sam3_tunnel_restored" @{ port = $p; down_s = $(if ($d) { [math]::Round($d, 1) } else { $null }) }
    }
    $state[$p] = $now
  }
}
$t1 = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds() / 1000.0
$sup = @(Get-Content "$SupervisorDir\events.jsonl" -Encoding utf8 -ErrorAction SilentlyContinue | ForEach-Object { try { $_ | ConvertFrom-Json } catch {} } | Where-Object { $_.wall -ge $t0 -and $_.wall -le $t1 })
Ev "tunnel_monitor_end" @{ drops = $drops; down_s_total = [math]::Round($downTotal, 1); supervisor_events = $sup.Count;
   supervisor_kinds = (($sup | Group-Object kind | ForEach-Object { "$($_.Name)=$($_.Count)" }) -join ",") }
