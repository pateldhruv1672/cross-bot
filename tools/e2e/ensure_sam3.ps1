# SAM 3 preflight for the xArm laptop launchers (Dhruv 2026-12-01: SAM 3 is required for every robot team). No connection is
# ever opened to the SAM 3 server (it serves one client; a probe can take it): only key resolution and loopback LISTEN checks.
#  1) Key, exactly as the xArm station resolves it (crossbot/perception/station_obs.sam3_client -> Sam3Client): a nonempty
#     SAM3_SERVER_KEY wins, else the owner-only key file stripped of whitespace; usable only if at least 16 bytes (UTF-8).
#     The value is never printed; only its source.
#  2) Port: CROSSBOT_SAM3_PORT (default 18741), the port the station client uses. It must be one of the ports the shared tunnel
#     supervisor forwards (tools/e2e/sam3_tunnel.ps1 -Ports, default list read from that script); an override outside that list
#     is refused explicitly (exit 13) instead of silently checking a port nobody forwards. The shared forwards are not changed.
#  3) If 127.0.0.1:<port> is not LISTENING, start the supervisor when it is not running (one instance per machine), wait.
# Exit 0 ready; 11 no usable key; 12 not listening on 127.0.0.1 in time; 13 port override not forwarded by the supervisor.
param([int]$WaitS = 30)
$Repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$Port = if ($env:CROSSBOT_SAM3_PORT) { [int]$env:CROSSBOT_SAM3_PORT } else { 18741 }

# 1) key
$KeyFile = Join-Path $env:USERPROFILE ".config\crossbot\sam3_server.key"
$KeySource = "missing"; $KeyBytes = 0
if ($env:SAM3_SERVER_KEY) {
  $KeySource = "SAM3_SERVER_KEY"; $KeyBytes = [Text.Encoding]::UTF8.GetByteCount($env:SAM3_SERVER_KEY)
} elseif (Test-Path -LiteralPath $KeyFile -PathType Leaf) {
  $KeySource = "key file"; $k_ = ([IO.File]::ReadAllText($KeyFile)).Trim(); $KeyBytes = [Text.Encoding]::UTF8.GetByteCount($k_); $k_ = $null
}
if ($KeyBytes -lt 16) {
  "SAM3_PREFLIGHT no usable SAM 3 key (source: $KeySource; a key needs at least 16 bytes): set SAM3_SERVER_KEY or write $KeyFile"; exit 11
}

# 2) port the supervisor forwards (a running supervisor's -Ports, else the script's default list)
$Tunnel = Join-Path $Repo "tools\e2e\sam3_tunnel.ps1"
$sup = @(Get-CimInstance Win32_Process -Filter "Name = 'powershell.exe'" | Where-Object { $_.CommandLine -match "sam3_tunnel\.ps1" })
$m = if ($sup.Count -gt 0) { [regex]::Match([string]$sup[0].CommandLine, "-Ports\s+([0-9,\s]+)") } else { $null }
$forwarded = if ($m -and $m.Success) { @($m.Groups[1].Value -split "[,\s]+" | Where-Object { $_ } | ForEach-Object { [int]$_ }) } else {
  $d = [regex]::Match((Get-Content -Raw $Tunnel), '\[int\[\]\]\$Ports\s*=\s*@\(([0-9,\s]+)\)')
  @($d.Groups[1].Value -split "[,\s]+" | Where-Object { $_ } | ForEach-Object { [int]$_ }) }
if ($forwarded -notcontains $Port) {
  "SAM3_PREFLIGHT CROSSBOT_SAM3_PORT=$Port is not forwarded by the SAM 3 tunnel supervisor (forwards $($forwarded -join ',')); unset the override or forward that port"; exit 13
}

# 3) loopback listener only
function Test-Sam3Loopback { [bool](Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Where-Object { $_.LocalAddress -eq "127.0.0.1" }) }
if (-not (Test-Sam3Loopback)) {
  if ($sup.Count -eq 0) {
    Start-Process powershell -WindowStyle Hidden -ArgumentList "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $Tunnel | Out-Null
    "SAM3_TUNNEL supervisor started"
  }
  for ($i = 0; $i -lt $WaitS -and -not (Test-Sam3Loopback); $i++) { Start-Sleep 1 }
}
if (-not (Test-Sam3Loopback)) {
  $other = @(Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | ForEach-Object { $_.LocalAddress })
  "SAM3_PREFLIGHT 127.0.0.1:$Port is not LISTENING after $WaitS s$(if ($other.Count) { ' (listening only on ' + ($other -join ',') + ')' }) (supervisor log: C:\Users\Dhruv\robotics\cafe\sam3_tunnel\events.jsonl)"; exit 12
}
"SAM3_OK 127.0.0.1:$Port LISTENING; key from $KeySource"
exit 0
