param(
  [Parameter(Mandatory=$true)][string]$LiveDir,     # run dir whose g1\ subdir is the G1 executor started by its owner (g1/tray-fix) under laptopIsaacClaim
  [Parameter(Mandatory=$true)][string]$Ns,          # namespace of the xArm run that offered deliver_tray (test:agent_teams:*; run with --keep-ns)
  [string]$Table = "table_a",                        # configured customer table (demo fixture, reported as DEMO-TABLE); must equal the executor's ready.json table
  [string]$Name = "",
  [int]$Timeout = 1800,
  [string]$Venv = "C:\Users\Dhruv\robotics\venvs\agent-teams"
)
# One-coffee cafe demo, G1 side (cross-bot/state/parallelRun/xarmCompletion/oneCoffeeDemo): the G1 LangGraph team joins the
# xArm run's namespace, claims the deliver_tray handover the xArm team offered after its verified release, carries the tray to
# the configured table, places it, and completes only after the Tray verifier passed on_target / released / stable.
# This script starts NO Isaac process: the G1 executor must already be running (one visible kit.exe) and ready.
# Start it DETACHED (Start-Process ... -RedirectStandardOutput), never nested in another powershell -File.
$ErrorActionPreference = "Continue"
$Repo = Split-Path -Parent (Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)))
$kits = @(Get-CimInstance Win32_Process -Filter "Name = 'kit.exe'")
if ($kits.Count -ne 1) { "expected exactly one running kit.exe (the G1 executor), found $($kits.Count)"; exit 3 }
$Ready = Join-Path $LiveDir "g1\ready.json"
if (-not (Test-Path $Ready)) { "G1 executor not ready: $Ready missing"; exit 7 }
$rd = Get-Content -Raw $Ready | ConvertFrom-Json
if ($rd.state -ne "idle_before_pick") { "G1 executor state is '$($rd.state)', expected idle_before_pick"; exit 8 }
if ($rd.table -and $rd.table -ne $Table) { "executor bound to $($rd.table), demo table is $Table"; exit 9 }
if ($Ns -notlike "test:agent_teams:*") { "namespace must be test:agent_teams:*"; exit 10 }
if (-not (Test-NetConnection 127.0.0.1 -Port 8002 -WarningAction SilentlyContinue).TcpTestSucceeded) { "Qwen tunnel 127.0.0.1:8002 is down"; exit 4 }
$NeoEnv = Join-Path $env:USERPROFILE ".crossbot\neo4j.env"
if (-not (Test-Path $NeoEnv)) { "missing $NeoEnv"; exit 5 }
if (-not $Name) { $Name = "g1demo_{0}" -f (Get-Date -Format MMdd_HHmmss) }
$Out = "C:\Users\Dhruv\robotics\sim-eval\g1-team\$Name"
New-Item -ItemType Directory -Force "$Out\team" | Out-Null
[ordered]@{ name = $Name; namespace = $Ns; live_dir = $LiveDir; table = $Table; ready_at_start = $rd; started = (Get-Date -Format o)
  team_worktree = $Repo; team_head = (git -C $Repo rev-parse HEAD); team_dirty = (git -C $Repo status --porcelain | Out-String).Trim() } |
  ConvertTo-Json -Depth 6 | Out-File -Encoding utf8 "$Out\run_header.json"
$env:CROSSBOT_QWEN_URL = "http://127.0.0.1:8002/v1"; $env:CROSSBOT_NEO4J_ENV = $NeoEnv; $env:PYTHONUNBUFFERED = "1"; $env:PYTHONPATH = $Repo
$env:CROSSBOT_G1_LIVE_SKILLS = "navigate_to,pick,carry,place"; $env:CROSSBOT_G1_DEMO_TABLE = $Table; $env:CROSSBOT_G1_READY = $Ready
& "$Venv\Scripts\python.exe" -m crossbot.agents.team.core.launch --backend live --live-dir $LiveDir --live-route g1=g1 `
  --ns $Ns --robots g1 --teams g1=crossbot.agents.team.g1:build_team --request none --mode team --layout-priors pack `
  --done-task deliver_tray --keep-ns --timeout $Timeout --out "$Out\team" *> "$Out\team_launcher.log"
# --done-task (core d118b2c): stops when a deliver_tray task that was open at join reaches a terminal state; joining starts
# the log cursor at the namespace's current seq, and layout priors add only missing entities (no placement facts), so the
# xArm's measured on(cup, tray) is kept. Live runs keep their namespace (forced). Strict observe(g1) reports the
# executor's ready.json pose; CROSSBOT_G1_READY stays as the G1 Navigation fallback only.
# Honest limit for the report: physical state does not cross the two Isaac processes; the G1 scene starts from its own
# tray and cups; the handover crosses only through shared memory and the EventLog (SCENE-SWAP).
"TEAM_EXIT $LASTEXITCODE $(Get-Date -Format o)" | Out-File -Append "$Out\exit.txt"
"run dir: $Out  namespace: $Ns  (the executor owner stops the G1 executor and encodes the 1x videos)"
