# Short sensor-only check of one robot in the visible cafe host (no teams): the CALLER holds laptopIsaacClaim and checked kit.exe = 0.
# Commands are then written to <Run>\live\<executor>\cmd by the checking chat; scoring truth goes to scoring files only.
#   & .\tools\e2e\run_sensor_check.ps1 -Run C:\Users\Dhruv\robotics\sensorcheck\go2_a1 -Robot go2 -KwargsJson '{"odometry":"leg","policy_obs":"imu","require_vlm":false,"vlm":"none"}'
param(
  [Parameter(Mandatory=$true)][string]$Run,
  [ValidateSet("go2","g1")][string]$Robot = "go2",
  [string]$KwargsJson = '{}',
  [string]$Usd = "C:\Users\Dhruv\robotics\crossbot-agents\envs\coffee_lab\usd\coffee_lab.usda",
  [string]$MemoryEnv = "C:\Users\Dhruv\.crossbot\neo4j.env",
  [string]$UsdLib = "C:\isaac-sim\extscache\omni.usd.libs-1.0.3+f9bf0dda.wx64.r.cp312"
)
$ErrorActionPreference = "Stop"
$repo = (Resolve-Path "$PSScriptRoot\..\..").Path
if (Test-Path $Run) { "run dir exists: $Run (use a fresh one)"; exit 3 }
if (Get-CimInstance Win32_Process -Filter "Name = 'kit.exe'") { "kit.exe is already running"; exit 3 }
New-Item -ItemType Directory -Force -Path "$Run\live" | Out-Null
$ns = "test:agent_teams:sensorcheck_" + (Split-Path $Run -Leaf)
$spec = @{experiment="sensor_check"; robots=@($Robot); namespace=$ns; memory_env=$MemoryEnv} | ConvertTo-Json
[System.IO.File]::WriteAllText("$Run\run_spec.json", $spec)
[System.IO.File]::WriteAllText("$Run\kwargs.json", $KwargsJson, [Text.UTF8Encoding]::new($false))
if ($Robot -eq "go2") { $bind = @("--bind","go2=go2_customer=crossbot.robots.go2.cafe_controller:go2?@$Run\kwargs.json") }
else { $bind = @("--bind","g1=g1=crossbot.agents.team.core.cafe_bindings:g1?@$Run\kwargs.json") }
$oldPath = $env:PATH
$env:PYTHONPATH = "$repo;$UsdLib"; $env:PATH = "$UsdLib\bin;$oldPath"
$ErrorActionPreference = "Continue"
& C:\isaac-sim\python.bat -m crossbot.agents.team.core.cafe_host --preflight-only --run-dir "$Run\live" --usd $Usd @bind --run-spec "$Run\run_spec.json" 2>&1 | ForEach-Object { "$_" } | Select-String -Pattern "^(PASS|FAIL)"
$pfx = $LASTEXITCODE
$ErrorActionPreference = "Stop"
$env:PYTHONPATH = $repo; $env:PATH = $oldPath
if ($pfx -ne 0) { "preflight failed ($pfx)"; exit 4 }
$hostArgs = @("-m","crossbot.agents.team.core.cafe_host","--run-dir","$Run\live","--usd",$Usd) + $bind + @("--run-spec","$Run\run_spec.json","--follow-cam",$Robot,"--preflight-json","$Run\live\preflight.json")
$h = Start-Process -FilePath "C:\isaac-sim\python.bat" -ArgumentList $hostArgs -WorkingDirectory $repo -PassThru -RedirectStandardOutput "$Run\host.out.log" -RedirectStandardError "$Run\host.err.log"
"HOST_PID $($h.Id)"
