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
  [string]$Go2Kw = "odometry=leg&require_vlm=false&policy_obs=sim",
  [string]$DelayRobot = "",
  [double]$DelayS = 0
)
$ErrorActionPreference = "Stop"
$repo = (Resolve-Path "$PSScriptRoot\..\..").Path
if (Test-Path $Run) { "run dir exists: $Run (use a fresh one)"; exit 3 }
if (-not $env:OPENROUTER_API_KEY) { "OPENROUTER_API_KEY is not in this process environment"; exit 7 }
New-Item -ItemType Directory -Force -Path "$Run\live","$Run\agents" | Out-Null
$spec = @{experiment="rendezvous"; robots=@("g1","go2"); namespace=$Ns; memory_env=$MemoryEnv} | ConvertTo-Json
Set-Content -Path "$Run\run_spec.json" -Value $spec -Encoding UTF8
$env:PYTHONPATH = $repo
$key = $env:OPENROUTER_API_KEY; Remove-Item Env:OPENROUTER_API_KEY            # the Isaac host never sees the key
$hostArgs = @("-m","crossbot.agents.team.core.cafe_host","--run-dir","$Run\live","--usd",$Usd,
  "--bind","g1=g1=crossbot.agents.team.core.cafe_bindings:g1?body=crossbot.robots.g1.cafe_body:CafeG1Body",
  "--bind","go2=go2_customer=crossbot.robots.go2.cafe_controller:go2?$Go2Kw",
  "--run-spec","$Run\run_spec.json","--follow-cam","g1,go2")
$h = Start-Process -FilePath "C:\isaac-sim\python.bat" -ArgumentList $hostArgs -WorkingDirectory $repo -PassThru `
       -RedirectStandardOutput "$Run\host.out.log" -RedirectStandardError "$Run\host.err.log"
"HOST_PID $($h.Id)"
$env:OPENROUTER_API_KEY = $key
foreach ($r in @(@("g1","g1"),@("go2","go2_customer"))) {
  $d = if ($DelayRobot -eq $r[0]) { $DelayS } else { 0 }
  $a = Start-Process -FilePath $Py -ArgumentList @("-m","crossbot.agents.rendezvous","agent","--robot",$r[0],"--executor",$r[1],"--live","$Run\live",
         "--ns",$Ns,"--memory-env",$MemoryEnv,"--out","$Run\agents\$($r[0])","--start-delay-s",$d) -WorkingDirectory $repo -PassThru `
         -RedirectStandardOutput "$Run\agents\$($r[0]).out.log" -RedirectStandardError "$Run\agents\$($r[0]).err.log"
  "AGENT_$($r[0])_PID $($a.Id)"
}
Remove-Item Env:OPENROUTER_API_KEY; $key = $null
"started; post the goal once both robots report idle: $Py -m crossbot.agents.rendezvous post-goal --ns $Ns --memory-env $MemoryEnv"
