# Supervised SSH tunnel to the Spark SAM 3 servers (laptop side). Auto-reconnects; every start, drop and restart is logged.
# The SAM 3 servers serve one client: this only forwards ports, it never opens a connection to them itself.
#   Start-Process powershell -WindowStyle Hidden -ArgumentList "-NoProfile","-ExecutionPolicy","Bypass","-File","tools\e2e\sam3_tunnel.ps1"
#   stop: New-Item C:\Users\Dhruv\robotics\cafe\sam3_tunnel\STOP   (one instance per machine, named mutex)
param(
  [string]$Dir = "C:\Users\Dhruv\robotics\cafe\sam3_tunnel",
  [string]$HostAlias = "spark",
  [int[]]$Ports = @(18741, 18742, 8012)   # SAM 3 x2 + 2B grounding (crossbot-cosmos2b-lora); a forward to a stopped server is harmless
)
$ErrorActionPreference = "Continue"
New-Item -ItemType Directory -Force $Dir | Out-Null
Remove-Item "$Dir\STOP" -ErrorAction SilentlyContinue
$mtx = New-Object System.Threading.Mutex($false, "Global\CrossbotSam3TunnelSupervisor")
if (-not $mtx.WaitOne(0)) { "supervisor already running"; exit 0 }
function Ev([string]$kind, [hashtable]$extra) {
  $o = [ordered]@{ t = (Get-Date).ToUniversalTime().ToString("o"); wall = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds() / 1000.0; kind = $kind; supervisor_pid = $PID }
  if ($extra) { foreach ($k in $extra.Keys) { $o[$k] = $extra[$k] } }
  Add-Content -Path "$Dir\events.jsonl" -Value ($o | ConvertTo-Json -Compress) -Encoding utf8
}
function Owners([int]$p) { @(Get-NetTCPConnection -LocalPort $p -State Listen -ErrorAction SilentlyContinue | ForEach-Object { $_.OwningProcess } | Select-Object -Unique) }
$fw = @(); foreach ($p in $Ports) { $fw += @("-L", "127.0.0.1:${p}:127.0.0.1:${p}") }
$sshArgs = @("-N", "-o", "BatchMode=yes", "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=3",
             "-o", "ConnectTimeout=10") + $fw + @($HostAlias)
Ev "supervisor_start" @{ ports = ($Ports -join ","); host = $HostAlias }
$restarts = 0; $otherLogged = $false
while ($true) {
  if (Test-Path "$Dir\STOP") { Ev "supervisor_stop" @{ restarts = $restarts }; break }
  $held = @($Ports | ForEach-Object { Owners $_ } | Where-Object { $_ })
  if ($held.Count -gt 0) {                      # another process (an old manual tunnel) holds the ports: do not fight it
    if (-not $otherLogged) { Ev "ports_held_by_other" @{ pids = ($held -join ",") }; $otherLogged = $true }
    Start-Sleep 5; continue
  }
  $otherLogged = $false
  $t0 = Get-Date
  $p = Start-Process -FilePath "ssh" -ArgumentList $sshArgs -PassThru -NoNewWindow -RedirectStandardError "$Dir\ssh.err.log"
  $up = $false
  for ($i = 0; $i -lt 30 -and -not $p.HasExited; $i++) {
    if (@($Ports | Where-Object { (Owners $_) -contains $p.Id }).Count -eq $Ports.Count) { $up = $true; break }
    Start-Sleep -Milliseconds 500
  }
  if ($up) {
    Ev "tunnel_up" @{ ssh_pid = $p.Id; restarts = $restarts }
    [System.IO.File]::WriteAllText("$Dir\status.json", ([ordered]@{ supervisor_pid = $PID; ssh_pid = $p.Id; up_since = $t0.ToUniversalTime().ToString("o"); restarts = $restarts } | ConvertTo-Json))
  }
  $p.WaitForExit()
  $err = (Get-Content "$Dir\ssh.err.log" -Tail 3 -ErrorAction SilentlyContinue) -join " | "
  Ev "tunnel_down" @{ ssh_pid = $p.Id; exit_code = $p.ExitCode; uptime_s = [math]::Round(((Get-Date) - $t0).TotalSeconds, 1); was_up = $up; stderr = $err }
  $restarts++
  Start-Sleep -Seconds ([math]::Min(10, 2 * [math]::Max(1, [math]::Min($restarts, 5))))
}
$mtx.ReleaseMutex()
