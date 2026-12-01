# SAM 3 preflight for laptop launchers (xArm station; Dhruv 2026-12-01: SAM 3 is required for every robot team).
# Requires a SAM 3 key (SAM3_SERVER_KEY or the owner-only key file, the same order crossbot/perception/sam3_client.py resolves)
# and the SAM 3 tunnel port LISTENING on this machine. Starts the supervised tunnel (tools/e2e/sam3_tunnel.ps1, one instance
# per machine) when it is not running. Listener-only checks: never Test-NetConnection or any connect probe, because the SAM 3
# server serves one client and a probe connection can take it. Exit 0 = ready; 11 = no key; 12 = port not listening in time.
param(
  [int]$Port = $(if ($env:CROSSBOT_SAM3_PORT) { [int]$env:CROSSBOT_SAM3_PORT } else { 18741 }),
  [int]$WaitS = 30
)
$Repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$KeyFile = Join-Path $env:USERPROFILE ".config\crossbot\sam3_server.key"
$KeySource = if ($env:SAM3_SERVER_KEY) { "SAM3_SERVER_KEY" } elseif (Test-Path $KeyFile) { "key file $KeyFile" } else { $null }
if (-not $KeySource) { "SAM3_PREFLIGHT no SAM 3 key: set SAM3_SERVER_KEY or create $KeyFile"; exit 11 }
function Test-Sam3Listening { [bool](Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) }
if (-not (Test-Sam3Listening)) {
  $sup = Get-CimInstance Win32_Process -Filter "Name = 'powershell.exe'" | Where-Object { $_.CommandLine -match "sam3_tunnel\.ps1" }
  if (-not $sup) {
    Start-Process powershell -WindowStyle Hidden -ArgumentList "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "$Repo\tools\e2e\sam3_tunnel.ps1" | Out-Null
    "SAM3_TUNNEL supervisor started"
  }
  for ($i = 0; $i -lt $WaitS -and -not (Test-Sam3Listening); $i++) { Start-Sleep 1 }
}
if (-not (Test-Sam3Listening)) {
  "SAM3_PREFLIGHT 127.0.0.1:$Port is not LISTENING after $WaitS s (supervisor log: C:\Users\Dhruv\robotics\cafe\sam3_tunnel\events.jsonl)"; exit 12
}
"SAM3_OK 127.0.0.1:$Port LISTENING; key from $KeySource"
exit 0
