# Start the Go2 + customer coffee-lab executor on this Windows laptop WITH the Isaac Sim window open (not headless).
#   tools\e2e\run_go2_customer.ps1 <run dir> [extra executor args]
# Spark services: Cosmos over Tailscale; SAM 3 and Qwen3.5 through an ssh tunnel (localhost-only on the Spark).
param([Parameter(Mandatory=$true)][string]$RunDir, [Parameter(ValueFromRemainingArguments=$true)]$Rest)
$ErrorActionPreference = "Continue"
$env:PYTHONUNBUFFERED = "1"
$Repo = (Resolve-Path "$PSScriptRoot\..\..").Path
New-Item -ItemType Directory -Force "$RunDir\go2_customer" | Out-Null
if (-not $env:CROSSBOT_G1_REVO2_USD) { $env:CROSSBOT_G1_REVO2_USD = "C:\Users\Dhruv\robotics\assets\g1_revo2\g1_revo2_pelvis_root\g1_revo2_pelvis_root.usda" }
if (-not $env:CROSSBOT_COSMOS_URL) { $env:CROSSBOT_COSMOS_URL = "http://100.104.2.79:8001" }
if (-not $env:CROSSBOT_QWEN_URL) { $env:CROSSBOT_QWEN_URL = "http://127.0.0.1:8002" }
if (-not (Get-NetTCPConnection -LocalPort 8002 -State Listen -ErrorAction SilentlyContinue)) {
  Get-CimInstance Win32_Process -Filter "Name='ssh.exe'" | Where-Object { $_.CommandLine -match '18742:127.0.0.1:18742' } | ForEach-Object { Stop-Process -Id $_.ProcessId -ErrorAction SilentlyContinue }
  Start-Process -WindowStyle Hidden ssh -ArgumentList "-N -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -L 18742:127.0.0.1:18742 -L 18741:127.0.0.1:18741 -L 8002:127.0.0.1:8002 spark"
  Start-Sleep 5 }
Set-Location $Repo
$argline = ($Rest | ForEach-Object { "$_" }) -join " "
cmd /c "C:\isaac-sim\python.bat tools\e2e\go2_customer_executor.py --windowed --exec-dir ""$RunDir\go2_customer"" $argline > ""$RunDir\go2_customer_console.log"" 2>&1"
