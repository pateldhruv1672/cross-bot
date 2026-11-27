# Full-system run (Dhruv 2026-11-26 15:40): G1 and Go2 run their complete LangGraph teams (planner, prediction check, safety,
# executor, audit, verifier, formation monitor; Go2 customer memory with SAM 3 + Cosmos on its own camera) against ONE visible
# cafe host. The operator posts one request: meet_at_guest (meet the guest's partner robot at the guest's table, then walk
# together to table_c). Nothing else is scripted: the G1 planner asks the Go2 for locate_person / accompany through the
# handover log. The CALLER holds laptopIsaacClaim and has checked that no kit.exe runs. OPENROUTER_API_KEY must be in this
# process environment (per-command secret); only the team launcher sees it.
#   & .\tools\e2e\run_fullsystem.ps1 -Run C:\Users\Dhruv\robotics\fullsystem\fs_1 -Ns test:agent_teams:fullsystem_1
param(
  [Parameter(Mandatory=$true)][string]$Run,
  [Parameter(Mandatory=$true)][string]$Ns,
  [string]$Request = "meet_at_guest",
  [string]$Params = '{"person": "guest_3", "then": "table_c"}',
  # The operator names the guest (identity is not perceivable); where the guest sits is the operator's statement, listed as
  # scenario input. It goes stale after the kind's freshness bound, so the G1 must have it re-observed (Go2 camera agent).
  [string]$Scenario = '[{"entity":"guest_3","type":"person","fact":["sitting_at","guest_3","table_b"]}]',
  [int]$Timeout = 2400,
  [string]$Usd = "C:\Users\Dhruv\robotics\crossbot-agents\envs\coffee_lab\usd\coffee_lab.usda",
  [string]$MemoryEnv = "C:\Users\Dhruv\.crossbot\neo4j.env",
  [string]$Py = "C:\Users\Dhruv\robotics\venvs\agent-teams\Scripts\python.exe",
  [string]$Go2Odometry = "leg", [string]$Go2PolicyObs = "sim", [string]$Go2Perception = "on",
  [string]$UsdLib = "C:\isaac-sim\extscache\omni.usd.libs-1.0.3+f9bf0dda.wx64.r.cp312"
)
$ErrorActionPreference = "Stop"
$repo = (Resolve-Path "$PSScriptRoot\..\..").Path
if (Test-Path $Run) { "run dir exists: $Run (use a fresh one)"; exit 3 }
if (Get-CimInstance Win32_Process -Filter "Name = 'kit.exe'") { "kit.exe is already running: refusing a second Isaac process"; exit 3 }
if (-not $env:OPENROUTER_API_KEY) { "OPENROUTER_API_KEY is not in this process environment"; exit 7 }
# listener check only: the SAM 3 servers serve one client, so never open a probe connection through the tunnel
if ($Go2Perception -ne "off" -and -not (Get-NetTCPConnection -LocalPort 18741 -State Listen -ErrorAction SilentlyContinue)) {
  "SAM 3 tunnel 127.0.0.1:18741 is down (Go2 camera agent needs it)"; exit 8 }
if ($Go2Perception -eq "on" -and -not (Get-NetTCPConnection -LocalPort 8001 -State Listen -ErrorAction SilentlyContinue)) {
  "Cosmos VLM tunnel 127.0.0.1:8001 is down (Go2 person confirmation needs it): ssh -N -L 8001:127.0.0.1:8001 spark"; exit 8 }
New-Item -ItemType Directory -Force -Path "$Run\live","$Run\teams" | Out-Null
$spec = @{experiment="full_system"; robots=@("g1","go2"); namespace=$Ns; memory_env=$MemoryEnv} | ConvertTo-Json
# Go2Perception: on = SAM 3 + Cosmos person confirmation; sam3 = SAM 3 masks + depth only (fallback V0, e.g. while the Spark GPU is
# busy and Cosmos times out); both need the SAM 3 tunnel
$go2kw = @{odometry=$Go2Odometry; policy_obs=$Go2PolicyObs; require_vlm=($Go2Perception -eq "on"); vlm=$(if ($Go2Perception -eq "on") { "cosmos" } else { "none" })} | ConvertTo-Json -Compress
[System.IO.File]::WriteAllText("$Run\go2_kwargs.json", $go2kw)
[System.IO.File]::WriteAllText("$Run\run_spec.json", $spec)
[System.IO.File]::WriteAllText("$Run\params.json", $Params, [Text.UTF8Encoding]::new($false))
[System.IO.File]::WriteAllText("$Run\scenario.json", $Scenario, [Text.UTF8Encoding]::new($false))
$hostBinds = @("--bind","g1=g1=crossbot.agents.team.core.cafe_bindings:g1?body=crossbot.robots.g1.cafe_body:CafeG1Body",
  "--bind","go2=go2_customer=crossbot.robots.go2.cafe_controller:go2?@$Run\go2_kwargs.json")
$hdr = [ordered]@{ request=$Request; params=$Params; namespace=$Ns; head=(git -C $repo rev-parse HEAD); dirty=(git -C $repo status --porcelain | Measure-Object).Count; started=(Get-Date -Format o); go2=$go2kw }
$hdr | ConvertTo-Json | Out-File -Encoding utf8 "$Run\run_header.json"
# 1) Kit-free preflight (pxr from omni.usd.libs in its own process only)
$oldPath = $env:PATH
$env:PYTHONPATH = "$repo;$UsdLib"; $env:PATH = "$UsdLib\bin;$oldPath"
$ErrorActionPreference = "Continue"
& C:\isaac-sim\python.bat -m crossbot.agents.team.core.cafe_host --preflight-only --run-dir "$Run\live" --usd $Usd @hostBinds --run-spec "$Run\run_spec.json" 2>&1 | ForEach-Object { "$_" } | Select-String -Pattern "^(PASS|FAIL)"
$pfx = $LASTEXITCODE
$ErrorActionPreference = "Stop"
$env:PYTHONPATH = $repo; $env:PATH = $oldPath
if ($pfx -ne 0) { "preflight failed ($pfx); not launching"; exit 4 }
$key = $env:OPENROUTER_API_KEY; Remove-Item Env:OPENROUTER_API_KEY            # the Isaac host never sees the key
$hostArgs = @("-m","crossbot.agents.team.core.cafe_host","--run-dir","$Run\live","--usd",$Usd) + $hostBinds + @(
  "--run-spec","$Run\run_spec.json","--follow-cam","g1,go2","--preflight-json","$Run\live\preflight.json")
$h = Start-Process -FilePath "C:\isaac-sim\python.bat" -ArgumentList $hostArgs -WorkingDirectory $repo -PassThru `
       -RedirectStandardOutput "$Run\host.out.log" -RedirectStandardError "$Run\host.err.log"
"HOST_PID $($h.Id)"
# 2) team launcher (detached): both teams, strict live bridge, one operator request; key only in its environment
$env:CROSSBOT_NEO4J_ENV = $MemoryEnv; $env:CROSSBOT_MEMORY_ENV = $MemoryEnv; $env:PYTHONUNBUFFERED = "1"; $env:PYTHONPATH = $repo
$env:CROSSBOT_PLANNER_PROVIDER = "openrouter"; $env:CROSSBOT_G1_LIVE_SKILLS = "navigate_to,pick,carry,place"
$env:CROSSBOT_G1_READY = "$Run\live\g1\ready.json"
$env:OPENROUTER_API_KEY = $key
$la = @("-m","crossbot.agents.team.core.launch","--backend","live","--live-dir","$Run\live","--live-route","g1=g1","go2=go2_customer",
  "--ns",$Ns,"--robots","g1","go2","--teams","g1=crossbot.agents.team.g1:build_team","go2=crossbot.agents.team.go2:build_team",
  "--request",$Request,"--params","@$Run\params.json","--scenario","@$Run\scenario.json","--planner-provider","openrouter","--timeout","$Timeout","--out","$Run\teams")
$l = Start-Process -FilePath $Py -ArgumentList $la -WorkingDirectory $repo -PassThru -RedirectStandardOutput "$Run\teams_launcher.out.log" -RedirectStandardError "$Run\teams_launcher.err.log"
"LAUNCHER_PID $($l.Id)"
Remove-Item Env:OPENROUTER_API_KEY; $key = $null
"started; stop with: New-Item $Run\live\STOP"
