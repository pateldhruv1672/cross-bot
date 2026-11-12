# Idempotent laptop setup for the distributed xArm sim (RTX laptop <-> DGX Spark over Tailscale).
# Bootstrap on a fresh laptop (once):  git clone spark:Dhruv/xarm_bimanual $env:USERPROFILE\robotics\xarm_bimanual
#   (needs the SSH steps below, so the very first time run this script from a copy, or follow docs/SETUP.md)
# Then:  powershell -ExecutionPolicy Bypass -File bridge\laptop\setup.ps1
$ErrorActionPreference = 'Stop'
$Repo = (Resolve-Path "$PSScriptRoot\..\..").Path; Set-Location $Repo
$Cfg = Get-Content "$Repo\bridge\config.json" -Raw | ConvertFrom-Json
$Spark = $Cfg.spark.tailscale_ip; $Report = [ordered]@{}
function Ok($k, $v) { $Report[$k] = $v; Write-Host ("[setup] {0}: {1}" -f $k, $v) }

# 1. Tailscale
$ts = 'C:\Program Files\Tailscale\tailscale.exe'
if (-not (Test-Path $ts)) { winget install --id Tailscale.Tailscale -e --silent --accept-package-agreements --accept-source-agreements --disable-interactivity | Out-Null }
$tsip = (& $ts ip -4 2>$null)
if (-not $tsip) { & $ts up --unattended --timeout=30s 2>&1 | Out-Host; throw 'Tailscale needs login: open the URL above with the Spark account, then rerun setup.' }
Ok 'tailscale_ip' $tsip
if ($tsip -ne $Cfg.laptop.tailscale_ip) { Write-Warning "laptop tailscale IP $tsip differs from bridge/config.json ($($Cfg.laptop.tailscale_ip)); update config and rerun Spark setup" }

# 2. SSH key, pinned host key, ssh config
$sshd = "$env:USERPROFILE\.ssh"; New-Item -ItemType Directory -Force $sshd | Out-Null
$key = "$sshd\id_ed25519_spark"
if (-not (Test-Path $key)) { ssh-keygen -t ed25519 -N '""' -C "$env:COMPUTERNAME->spark" -f $key -q }
$kh = "$sshd\known_hosts"; $line = "$Spark $($Cfg.spark.ssh_host_key)"
if (-not (Test-Path $kh) -or -not (Select-String -Path $kh -SimpleMatch $line -Quiet)) { Add-Content -Path $kh -Value $line -Encoding ascii }
$cfgf = "$sshd\config"
if (-not (Test-Path $cfgf) -or -not (Select-String -Path $cfgf -Pattern '^Host spark$' -Quiet)) {
  Add-Content -Path $cfgf -Encoding ascii -Value @"

Host spark
    HostName $Spark
    User $($Cfg.spark.user)
    IdentityFile ~/.ssh/id_ed25519_spark
    IdentitiesOnly yes
    StrictHostKeyChecking yes
    ServerAliveInterval 15
    ServerAliveCountMax 4
"@ }
$who = (ssh -o BatchMode=yes -o ConnectTimeout=15 spark hostname 2>&1)
if ($LASTEXITCODE -ne 0) { Write-Host "Public key to authorize on the Spark (commit it to bridge/keys/ and run bridge/spark/setup.sh):"; Get-Content "$key.pub"; throw "ssh to spark failed: $who" }
Ok 'ssh' "key login to $who with pinned host key"

# 3. Windows firewall: allow ROS 2 / DDS UDP and nothing else from the Spark's tailnet address
$rule = 'xarm-ros2-dds-from-spark'
if (-not (Get-NetFirewallRule -DisplayName $rule -ErrorAction SilentlyContinue)) {
  New-NetFirewallRule -DisplayName $rule -Direction Inbound -Protocol UDP -LocalPort 7400-7700,18150-18399 -RemoteAddress $Spark -Action Allow -Profile Any | Out-Null }
Ok 'firewall' $rule

# 4. Native helpers and Python deps for Isaac (kept outside the Isaac install)
powershell -NoProfile -ExecutionPolicy Bypass -File "$PSScriptRoot\build_alignment.ps1" | Out-Host
$pyd = "$Repo\bridge\local\pydeps"
# native tools write notices to stderr; run them through cmd so Windows PowerShell 5.1 does not turn those into errors
if (-not (Test-Path "$pyd\msgpack")) { cmd /c "`"$($Cfg.laptop.isaac_sim_path)\python.bat`" -m pip install --quiet --disable-pip-version-check --target `"$pyd`" msgpack==1.1.0 2>&1" | Out-Host }
if (-not (Test-Path "$pyd\msgpack")) { throw 'msgpack install failed' }
Ok 'pydeps' ((Get-ChildItem $pyd -Directory | Select-Object -ExpandProperty Name) -join ',')
$ven = "$Repo\bridge\local\vendor"; New-Item -ItemType Directory -Force $ven | Out-Null
cmd /c "scp -q -r -o BatchMode=yes spark:$($Cfg.spark.cloak_repo)/src/openpi_client `"$ven`" 2>&1" | Out-Host
if (-not (Test-Path "$ven\openpi_client\websocket_client_policy.py")) { throw 'openpi_client copy failed' }
Ok 'openpi_client' "copied by scp from spark:$($Cfg.spark.cloak_repo)/src/openpi_client"

# 5. Episode folder
$eps = $Cfg.laptop.episodes_dir -replace '%USERPROFILE%', $env:USERPROFILE; New-Item -ItemType Directory -Force $eps | Out-Null
Ok 'episodes_dir' $eps
$Report | ConvertTo-Json | Set-Content "$Repo\bridge\local\setup_report.json"
Write-Host '[setup] laptop ready'
