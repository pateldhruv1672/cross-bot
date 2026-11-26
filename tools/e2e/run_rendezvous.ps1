# G1 + Go2 rendezvous experiment in the visible cafe host (one Isaac process). The CALLER holds laptopIsaacClaim and has checked
# that no kit.exe runs. OPENROUTER_API_KEY must be in this process environment (per-command secret); it is passed to the two
# agent processes only. Usage (from the repo worktree):
#   powershell -File tools/e2e/run_rendezvous.ps1 -Run C:\Users\Dhruv\robotics\rendezvous\rv_1 -Ns test:agent_teams:rendezvous_1 [-DelayRobot g1 -DelayS 40]
param(
  [Parameter(Mandatory=$true)][string]$Run,
  [Parameter(Mandatory=$true)][string]$Ns,
  [string]$Usd = "C:\Users\Dhruv\robotics\crossbot-agents\envs\coffee_lab\usd\coffee_lab.usda",
  [string]$MemoryEnv = "C:\Users\Dhruv\.crossbot\neo4j.env",
  [string]$Py = "C:\Users\Dhruv\robotics\venvs\agent-teams\Scripts\python.exe",
  [string]$Go2Odometry = "leg", [string]$Go2PolicyObs = "sim",
  [string]$UsdLib = "C:\isaac-sim\extscache\omni.usd.libs-1.0.3+f9bf0dda.wx64.r.cp312",
  [string]$DelayRobot = "",
  [double]$DelayS = 0
)
$ErrorActionPreference = "Stop"
$repo = (Resolve-Path "$PSScriptRoot\..\..").Path
if (Test-Path $Run) { "run dir exists: $Run (use a fresh one)"; exit 3 }
if (-not $env:OPENROUTER_API_KEY) { "OPENROUTER_API_KEY is not in this process environment"; exit 7 }
New-Item -ItemType Directory -Force -Path "$Run\live","$Run\agents" | Out-Null
$spec = @{experiment="rendezvous"; robots=@("g1","go2"); namespace=$Ns; memory_env=$MemoryEnv} | ConvertTo-Json
# binding kwargs through a file (cmd.exe treats & as a command separator); pxr for the Kit-free preflight
$go2kw = @{odometry=$Go2Odometry; policy_obs=$Go2PolicyObs; require_vlm=$false} | ConvertTo-Json -Compress
[System.IO.File]::WriteAllText("$Run\go2_kwargs.json", $go2kw)
[System.IO.File]::WriteAllText("$Run\run_spec.json", $spec)
$hostBinds = @("--bind","g1=g1=crossbot.agents.team.core.cafe_bindings:g1?body=crossbot.robots.g1.cafe_body:CafeG1Body",
  "--bind","go2=go2_customer=crossbot.robots.go2.cafe_controller:go2?@$Run\go2_kwargs.json")
# 1) Kit-free preflight in its own process, with pxr from omni.usd.libs (must not leak into the Kit process)
$oldPath = $env:PATH
$env:PYTHONPATH = "$repo;$UsdLib"; $env:PATH = "$UsdLib\bin;$oldPath"
$ErrorActionPreference = "Continue"                         # pxr writes reference warnings to stderr; judge by the exit code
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
$env:OPENROUTER_API_KEY = $key
$env:PYTHONPATH = $repo
foreach ($r in @(@("g1","g1"),@("go2","go2_customer"))) {
  $d = if ($DelayRobot -eq $r[0]) { $DelayS } else { 0 }
  $a = Start-Process -FilePath $Py -ArgumentList @("-m","crossbot.agents.rendezvous","agent","--robot",$r[0],"--executor",$r[1],"--live","$Run\live",
         "--ns",$Ns,"--memory-env",$MemoryEnv,"--out","$Run\agents\$($r[0])","--start-delay-s",$d) -WorkingDirectory $repo -PassThru `
         -RedirectStandardOutput "$Run\agents\$($r[0]).out.log" -RedirectStandardError "$Run\agents\$($r[0]).err.log"
  "AGENT_$($r[0])_PID $($a.Id)"
}
Remove-Item Env:OPENROUTER_API_KEY; $key = $null
"started; post the goal once both robots report idle: $Py -m crossbot.agents.rendezvous post-goal --ns $Ns --memory-env $MemoryEnv"
