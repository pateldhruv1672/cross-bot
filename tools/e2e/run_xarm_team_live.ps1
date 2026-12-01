param(
  [int]$Scene = 788,
  [string]$Name = "",
  [ValidateSet("team","baseline")][string]$Mode = "team",
  [string]$Request = "serve_coffee",
  [string]$Scenario = '[{"entity":"guest_1","type":"person","fact":["sitting_at","guest_1","table_a"]}]',
  [string]$DoneOffer = "deliver_tray",
  [ValidateSet("none","pack")][string]$LayoutPriors = "none",   # scene 788 is not the coffee_lab layout: no pack priors
  [string]$Params = "{}",
  [int]$Timeout = 0,      # 0 = no run timeout (no budget; stop the run by hand). The executor no-result watchdog stays.
  [string]$PrimsWorktree = "",     # empty = this integration worktree (single-branch policy)
  [string]$MinPrims = "f7b4b1b",   # station primitives: measured tray/cup support (0cdb5c8, ac8e0af), scalar size facts
  [string]$Venv = "C:\Users\Dhruv\robotics\venvs\agent-teams",
  [int]$Port = 18754,              # cuRobo planner port on Spark (fix-3h+ service)
  [ValidateSet("sim-fill-unverified","verified-press-assumed-fill")][string]$TrialProfile = "verified-press-assumed-fill",
  [ValidateSet("local","openrouter")][string]$PlannerProvider = "openrouter"   # OpenRouter default (qwen/qwen3.5-35b-a3b); key only via per-run env
)
# xArm team -> core live bridge (strict) -> xArm station primitives executor, one visible Isaac process on this laptop.
# B6: the station and the team share ONE Neo4j database (Spark :7687, ~\.crossbot\neo4j.env; the station allows it only for
#     test:agent_teams:* namespaces since 832ce3d) and ONE run namespace
#     test:agent_teams:<unix>:<hex> chosen here; the launcher writes readback.json (fresh Neo4j load) per run.
# B7: team processes run from this worktree with their own venv (not the Isaac python). Qwen via the ssh tunnel 127.0.0.1:8002.
# Before running: hold cross-bot/state/parallelRun/laptopIsaacClaim (read, write, re-read) and verify no kit.exe is running.
# Start this script DETACHED from the terminal session (Start-Process ... -RedirectStandardOutput), never nested.
$ErrorActionPreference = "Continue"
$Repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
if (-not $PrimsWorktree) { $PrimsWorktree = $Repo }
if (Get-CimInstance Win32_Process -Filter "Name = 'kit.exe'") { "kit.exe is already running: refusing to start a second Isaac process"; exit 3 }
# OpenRouter trial: OPENROUTER_API_KEY must arrive in this process environment (terminal per-command secrets=, or typed into this
# window's $env for this run only). Never pass it as an argument or write it to a file. It is held in a script variable and
# exposed ONLY to the team launcher below, not to the Isaac station process.
$OrKey = $null
if ($PlannerProvider -eq "openrouter") {
  if (-not $env:OPENROUTER_API_KEY) { "PlannerProvider openrouter: OPENROUTER_API_KEY is not set in this process environment"; exit 7 }
  $OrKey = $env:OPENROUTER_API_KEY; Remove-Item Env:OPENROUTER_API_KEY
} else {
  Remove-Item Env:OPENROUTER_API_KEY -ErrorAction SilentlyContinue
  if (-not (Test-NetConnection 127.0.0.1 -Port 8002 -WarningAction SilentlyContinue).TcpTestSucceeded) { "Qwen tunnel 127.0.0.1:8002 is down"; exit 4 }
}
git -C $PrimsWorktree merge-base --is-ancestor $MinPrims HEAD 2>$null
if ($LASTEXITCODE -ne 0) { "station worktree $PrimsWorktree is not at $MinPrims or later (HEAD $(git -C $PrimsWorktree rev-parse --short HEAD)); update it first"; exit 6 }
$NeoEnv = Join-Path $env:USERPROFILE ".crossbot\neo4j.env"
if (-not (Test-Path $NeoEnv)) { "missing $NeoEnv"; exit 5 }
# SAM 3 is required (Dhruv 2026-12-01): key present and the tunnel port LISTENING before the station (Isaac) starts
& "$Repo\tools\e2e\ensure_sam3.ps1"
if ($LASTEXITCODE -ne 0) { "SAM 3 preflight failed (exit $LASTEXITCODE): not starting Isaac"; exit 9 }
$unix = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds(); $hex = -join ((1..8) | ForEach-Object { "{0:x}" -f (Get-Random -Max 16) })
$Ns = "test:agent_teams:${unix}:${hex}"
if (-not $Name) { $Name = "xteam_{0}_{1}_{2}" -f $Mode, $Scene, (Get-Date -Format MMdd_HHmmss) }
$Out = "C:\Users\Dhruv\robotics\sim-eval\xarm-prims\$Name"
New-Item -ItemType Directory -Force "$Out\live\station", "$Out\team" | Out-Null
$Overlay = Join-Path $Repo ".overlay.json"      # written by the overlay sync: which team-branch commit each overlaid directory came from
$hdr = [ordered]@{ planner_provider = $PlannerProvider; trial_profile = $TrialProfile; planner_port = $Port; overlay = $(if (Test-Path $Overlay) { Get-Content -Raw $Overlay | ConvertFrom-Json } else { $null }); name = $Name; scene = $Scene; mode = $Mode; namespace = $Ns; neo4j_env = $NeoEnv; started = (Get-Date -Format o)
  team_worktree = $Repo; team_head = (git -C $Repo rev-parse HEAD); team_overlay = (git -C $Repo status --porcelain | Out-String).Trim()
  prims_worktree = $PrimsWorktree; prims_head = (git -C $PrimsWorktree rev-parse HEAD); prims_dirty = (git -C $PrimsWorktree status --porcelain | Measure-Object).Count }
$hdr | ConvertTo-Json | Out-File -Encoding utf8 "$Out\run_header.json"

# 1) station executor (visible Isaac) in the shared database + namespace
$env:CROSSBOT_MEMORY_ENV = $NeoEnv; $env:CROSSBOT_MEMORY_NS = $Ns; $env:CROSSBOT_MEMORY_WRITER = "xarm7_bimanual"; $env:CROSSBOT_TRIAL_PROFILE = $TrialProfile
# The station executor (tools/datagen/collect.py) reads its brew profile from CROSSBOT_RUN_PROFILE, not CROSSBOT_TRIAL_PROFILE; unset it
# defaults to strict, which publishes neither brewed_with nor assumed_contents (agentic xArm run 4: verified press, no brew facts).
# Same two settings as the cafe host's station (crossbot/robots/xarm/cafe_station.py): both trial profiles skip the post-brew look.
$env:CROSSBOT_RUN_PROFILE = $TrialProfile; $env:CROSSBOT_POST_BREW_LOOK = "0"
Start-Process powershell -ArgumentList "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "$PrimsWorktree\tools\datagen\run_primitives_laptop.ps1", "-Scene", "$Scene", "-Name", "$Name", "-Port", "$Port" `
  -WorkingDirectory $PrimsWorktree -RedirectStandardOutput "$Out\station_console.log" -RedirectStandardError "$Out\station_console.err"

# 2) team processes + strict live bridge (waits for station ready.json). JSON args go through files: PowerShell 5.1 strips
#    embedded double quotes from native-command arguments.
[IO.File]::WriteAllText("$Out\scenario.json", $Scenario, [Text.UTF8Encoding]::new($false))
[IO.File]::WriteAllText("$Out\params.json", $Params, [Text.UTF8Encoding]::new($false))
$env:CROSSBOT_QWEN_URL = "http://127.0.0.1:8002/v1"; $env:CROSSBOT_NEO4J_ENV = $NeoEnv; $env:PYTHONUNBUFFERED = "1"; $env:PYTHONPATH = $Repo
$env:CROSSBOT_PLANNER_PROVIDER = $PlannerProvider; $env:CROSSBOT_TRIAL_PROFILE = $TrialProfile; $env:CROSSBOT_RUN_DIR = $Out
if ($OrKey) { $env:OPENROUTER_API_KEY = $OrKey }
& "$Venv\Scripts\python.exe" -m crossbot.agents.team.core.launch --backend live --live-dir "$Out\live" --live-route xarm7_bimanual=station `
  --ns $Ns --robots xarm7_bimanual --teams xarm7_bimanual=crossbot.agents.team.xarm:build_team --request $Request --mode $Mode `
  --scenario "@$Out\scenario.json" --done-offer $DoneOffer --layout-priors $LayoutPriors --trial-profile $TrialProfile --params "@$Out\params.json" --timeout $Timeout --out "$Out\team" *> "$Out\team_launcher.log"
$TeamExit = $LASTEXITCODE
Remove-Item Env:OPENROUTER_API_KEY -ErrorAction SilentlyContinue; $OrKey = $null
"TEAM_EXIT $TeamExit $(Get-Date -Format o)" | Out-File -Append "$Out\exit.txt"

# 3) stop the station (1x videos are encoded on STOP) and wait for it to exit
New-Item -ItemType File -Force "$Out\live\STOP", "$Out\live\station\STOP" | Out-Null
$t0 = Get-Date
while ((Get-CimInstance Win32_Process -Filter "Name = 'kit.exe'") -and ((Get-Date) - $t0).TotalSeconds -lt 600) { Start-Sleep 5 }
"STATION_EXITED $(-not (Get-CimInstance Win32_Process -Filter "Name = 'kit.exe'")) $(Get-Date -Format o)" | Out-File -Append "$Out\exit.txt"
"run dir: $Out  namespace: $Ns  readback: $Out\team\readback.json"
