# Integrated cafe run: ONE visible Isaac host (xArm station at the lowered 0.784 m setup + G1 + Go2, customer arrival scenario) and,
# in -Mode full, the three robots' LangGraph teams (Qwen3.5-35B via OpenRouter, pinned, no retries) coordinating only through the
# shared Neo4j canvas + EventLog. No request, no scenario facts, no events: the arriving customer is the only trigger.
#
#   -Mode preflight  services (cafe_services.py) + Kit-free host preflight, nothing launched
#   -Mode host       preflight, then the visible host only (no teams, no planner calls): bring-up check; stop with New-Item <Run>\live\STOP
#   -Mode team       preflight, host and a SUBSET of teams (-Teams go2 | xarm7_bimanual | g1): component team checks, not the trial
#   -Mode full       preflight, host and the three teams. Needs -ConfirmedTrial and OPENROUTER_API_KEY in THIS process environment
#
# The CALLER holds cross-bot/state/parallelRun/laptopIsaacClaim (read, write, re-read) for host/full and starts this script detached.
# The station uses its own cuRobo planner for the lowered setup (Spark tools/curobo/start_cafe_planner.sh, default :18737); the shared
# planners (18733/18735/18736, 0.900 m) are refused. SAM 3 and cuRobo are checked by listener only (single-client services).
#   & .\tools\e2e\run_cafe.ps1 -Run C:\Users\Dhruv\robotics\cafe\c1 -Mode preflight
param(
  [Parameter(Mandatory=$true)][string]$Run,
  [ValidateSet("preflight","host","team","full")][string]$Mode = "preflight",
  [string[]]$Teams = @("xarm7_bimanual","g1","go2"),
  [string]$Request = "none", [string]$Params = "{}", [string]$TeamScenario = "[]",   # not $Scenario: PowerShell names are case-insensitive and $scenario is the host factory
  [string]$DoneOffer = "", [string]$DoneTask = "deliver_tray",
  [string]$Ns = "",
  [string]$Usd = "C:\Users\Dhruv\robotics\crossbot-wt\integration-thesis\envs\coffee_lab\usd\coffee_lab.usda",
  [string]$MemoryEnv = "C:\Users\Dhruv\.crossbot\neo4j.env",
  [string]$Py = "C:\Users\Dhruv\robotics\venvs\agent-teams\Scripts\python.exe",
  [string]$UsdLib = "C:\isaac-sim\extscache\omni.usd.libs-1.0.3+f9bf0dda.wx64.r.cp312",
  [string]$PlannerHost = "100.104.2.79", [int]$PlannerPort = 18737,
  [string]$CosmosUrl = "http://100.104.2.79:8001",
  [ValidateSet("cosmos8b","cosmos2b-lora")][string]$Grounding = "cosmos8b",
  [string]$GroundingUrl = "http://127.0.0.1:8012",   # Spark 127.0.0.1:8012 via the supervised tunnel
  [string]$G1Body = "crossbot.robots.g1.cafe_body:CafeG1Body",
  [string]$G1KwargsJson = "{}",
  [double]$XArmPersonWatchS = -1,   # xArm station person watch period (s); -1 = station default (2.0), 0 = off
  [string]$G1LiveSkills = "navigate_to,pick,carry,place",   # skills the G1 executor runs in the cafe (CROSSBOT_G1_LIVE_SKILLS)
  [string]$FollowCam = "g1,go2",
  [double]$CamHz = 15, [string]$CamRes = "848x480",   # recorder only (host --cam-hz/--cam-res); videos stay 1x sim time. e2ediag_4 crashed in rtx.rtxsensor with 10 cameras at 15 Hz 848x480 (F4-1)
  [int]$Timeout = 0,
  [ValidateSet("table_b","table_a","table_c")][string]$GuestTable = "table_b",   # Dhruv 20:15: reachable table for delivery runs; table_c = clearance-refusal test
  [string]$GuestSeat = "",                                                       # override the chair (layout prop id)
  [ValidateSet("model","rules-baseline")][string]$Predictor = "model",          # outcome prediction; rules-baseline only for the RQ2 comparison
  [ValidateSet("sim-fill-unverified","verified-press-assumed-fill")][string]$TrialProfile = "sim-fill-unverified",   # verified-press-assumed-fill: Dhruv 2026-11-29 brewPolicy (press verified, fill ASSUMED, never measured)
  [int]$MaxRepeat = 5,
  [switch]$AllowRules,                                                           # labelled diagnostic only: run even if the zero-rule gate fails                                                           # watchdog: identical failed results in a row before stopping
  [switch]$Watchdog,            # e2e diagnostic run: harness stops on safety contact, 15 min sim no progress or 45 min sim (tools/e2e/diag_watchdog.py)
  [double]$MaxSim = 2700, [double]$Stall = 900,
  [switch]$ConfirmedTrial
)
$ErrorActionPreference = "Stop"
$Teams = @($Teams | ForEach-Object { $_ -split "," } | Where-Object { $_ })     # -File passes "a,b" as one string
$repo = (Resolve-Path "$PSScriptRoot\..\..").Path
$setup = Join-Path $repo "envs\coffee_lab\setup_station_lowered.json"
# guest seat per table: a free chair whose west-side approach (cafe_scenario.customer_path) is clear of furniture
$seatOf = @{ table_b = "chair_b_w1"; table_a = "chair_a_w1"; table_c = "chair_c_s1" }
if (-not $GuestSeat) { $GuestSeat = $seatOf[$GuestTable] }
if (Test-Path $Run) { "run dir exists: $Run (use a fresh one)"; exit 3 }
if ($Mode -ne "preflight" -and (Get-CimInstance Win32_Process -Filter "Name = 'kit.exe'")) { "kit.exe is already running: refusing a second Isaac process"; exit 3 }
if ($Mode -eq "full" -and -not $ConfirmedTrial) { "-Mode full is the integrated trial: pass -ConfirmedTrial only after the coordinator confirms it"; exit 9 }
if ($Mode -eq "full" -and ($Teams.Count -ne 3 -or $Request -ne "none" -or $TeamScenario -ne "[]")) { "-Mode full runs all three teams with no request and no scenario"; exit 9 }
if ($Mode -in @("team","full") -and -not $env:OPENROUTER_API_KEY) { "OPENROUTER_API_KEY is not in this process environment"; exit 7 }
if (-not (Test-Path $setup)) { "missing $setup"; exit 5 }
$launchHasPredictor = [bool](Select-String -Path "$repo\crossbot\agents\team\core\launch.py" -Pattern '"--predictor"' -Quiet)
if ($Mode -in @("team","full") -and -not $launchHasPredictor -and $Predictor -ne "rules-baseline") {
  "launch.py has no --predictor on this commit: a model-predictor run is not possible (use -Predictor rules-baseline only for the labelled RQ2 baseline)"; exit 8 }
if (-not (Test-Path (Join-Path $repo "envs\coffee_lab\assets\simready\espresso_visual"))) {
  "repo assets missing: envs\coffee_lab\assets\simready\espresso_visual (gitignored; without it the station builds a box proxy machine)"; exit 5 }
if (-not $Ns) {
  $unix = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds(); $hex = -join ((1..8) | ForEach-Object { "{0:x}" -f (Get-Random -Max 16) })
  $Ns = "test:agent_teams:cafe_${unix}_${hex}" }
New-Item -ItemType Directory -Force -Path "$Run\live", "$Run\teams" | Out-Null

# provenance: the exact clean commit of ONE integration branch, already on GitHub (no overlays)
$ErrorActionPreference = "Continue"
$head = (git -C $repo rev-parse HEAD).Trim(); $branch = (git -C $repo rev-parse --abbrev-ref HEAD).Trim()
$dirty = (git -C $repo status --porcelain --untracked-files=no | Measure-Object).Count
$pushed = [bool]((git -C $repo branch -r --contains $head 2>$null) | Where-Object { $_ -match "github/" })
$ErrorActionPreference = "Stop"

function Write-Json($path, $obj) { [System.IO.File]::WriteAllText($path, ($obj | ConvertTo-Json -Depth 8), [Text.UTF8Encoding]::new($false)) }
$xkw = [ordered]@{ profile = $TrialProfile; planner_host = $PlannerHost; planner_port = $PlannerPort; cosmos_url = $CosmosUrl }
if ($XArmPersonWatchS -ge 0) { $xkw.person_watch_s = $XArmPersonWatchS }
Write-Json "$Run\xarm_kwargs.json" $xkw
$g1kw = [ordered]@{ body = $G1Body }
($G1KwargsJson | ConvertFrom-Json).PSObject.Properties | ForEach-Object { $g1kw[$_.Name] = $_.Value }
Write-Json "$Run\g1_kwargs.json" $g1kw
# Go2: robot-centric trio (core 2026-11-27 16:0x): leg odometry + IMU policy observation + L1 lidar re-anchoring; Cosmos + SAM 3 perception
Write-Json "$Run\go2_kwargs.json" ([ordered]@{ odometry = "leg"; policy_obs = "imu"; lidar = $true; require_vlm = $true; vlm = "cosmos" })
$routes = [ordered]@{ xarm7_bimanual = "station"; g1 = "g1"; go2 = "go2_customer" }
$spec = [ordered]@{
  experiment = "cafe_trial"; robots = @("xarm7_bimanual","g1","go2"); namespace = $Ns; memory_env = $MemoryEnv; neo4j_env = $MemoryEnv
  request = "none"; scenario = $null; events = $null; backend = "live"; routes = $routes; layout_priors = "pack"
  planner_backend = "openrouter:qwen/qwen3.5-35b-a3b"; trial_profile = $TrialProfile; env_pack = "coffee_lab"
  core_commit = $head; overlays = @(); single_branch = [ordered]@{ branch = $branch; commit = $head; clean = ($dirty -eq 0); pushed = $pushed }
  guest = [ordered]@{ table = $GuestTable; seat = $GuestSeat; purpose = $(if ($GuestTable -eq "table_c") { "clearance-refusal test (table_c delivery stand-off is unreachable under the clearance rules)" } else { "delivery" }) }
  predictor = $Predictor
  setup = $setup; mode = $Mode; grounding = $Grounding; teams = $Teams; team_request = $Request; team_scenario = $TeamScenario
  watchdog = $(if ($Watchdog) { [ordered]@{ max_sim_s = $MaxSim; stall_s = $Stall } } else { $null })
  label = $(if ($Mode -eq "team") { "component team check (" + ($Teams -join ",") + "), not the integrated trial" } elseif ($Mode -eq "full") { "integrated trial" } else { $Mode })
  services = [ordered]@{ ssh_host = "spark"; cosmos_url = $CosmosUrl; cosmos_model = "Cosmos-Reason2-8B"; sam3_ports = @(18742, 18741)
    planner_host = $PlannerHost; planner_port = $PlannerPort; planner_unit = "crossbot-cafe-planner-$PlannerPort"
    planner_setup = "setup_station_lowered.json"; grounding = $Grounding; grounding_url = $GroundingUrl }
  services_report = "$Run\services.json"; started = (Get-Date -Format o) }
Write-Json "$Run\run_spec.json" $spec
$hostBinds = @(
  "--bind", "xarm7_bimanual=station=crossbot.robots.xarm.cafe_station:station?@$Run\xarm_kwargs.json",
  "--bind", "g1=g1=crossbot.agents.team.core.cafe_bindings:g1?@$Run\g1_kwargs.json",
  "--bind", "go2=go2_customer=crossbot.robots.go2.cafe_controller:go2?@$Run\go2_kwargs.json")
$scenario = "crossbot.robots.go2.cafe_scenario:customer_arrival"

# the same environment for every process: lowered station setup, Cosmos over Tailscale, grounding choice, run profile
$env:CROSSBOT_SETUP = $setup; $env:CROSSBOT_COSMOS_URL = $CosmosUrl; $env:CROSSBOT_GROUNDING = $Grounding
$env:CROSSBOT_CAFE_CUSTOMER_SEAT = $GuestSeat; $env:CROSSBOT_PREDICTOR = $Predictor; $env:CROSSBOT_RUN_DIR = $Run
$env:CROSSBOT_GROUNDING_URL = $GroundingUrl; $env:CROSSBOT_TRIAL_PROFILE = $TrialProfile; $env:PYTHONUNBUFFERED = "1"
$env:CROSSBOT_G1_LIVE_SKILLS = $G1LiveSkills    # without it the G1 team may plan skills the cafe executor refuses
Remove-Item Env:CROSSBOT_G1_DEMO_TABLE -ErrorAction SilentlyContinue   # cafe runs have no demo table

# 0) SAM 3 tunnel: supervised (auto-reconnect, every drop logged to C:\Users\Dhruv\robotics\cafe\sam3_tunnel\events.jsonl)
if (-not (Get-CimInstance Win32_Process -Filter "Name = 'powershell.exe'" | Where-Object { $_.CommandLine -match "sam3_tunnel\.ps1" })) {
  Start-Process powershell -WindowStyle Hidden -ArgumentList "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "$repo\tools\e2e\sam3_tunnel.ps1" | Out-Null
  for ($i = 0; $i -lt 30 -and -not ((Get-NetTCPConnection -LocalPort 18741 -State Listen -ErrorAction SilentlyContinue) -and
       (Get-NetTCPConnection -LocalPort 18742 -State Listen -ErrorAction SilentlyContinue)); $i++) { Start-Sleep 1 }
  "SAM3_TUNNEL supervisor started"
}
# 1) live services (team venv: Neo4j driver, ssh); listener-only for SAM 3 and cuRobo
$env:PYTHONPATH = $repo
$svcArgs = @("-m", "crossbot.agents.team.core.cafe_services", "--run-spec", "$Run\run_spec.json", "--out", "$Run\services.json")
if ($Mode -in @("team","full")) { $svcArgs += "--need-openrouter" }
$ErrorActionPreference = "Continue"
& $Py @svcArgs 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath "$Run\services.log"
$svx = $LASTEXITCODE
# 1b) zero-rule gate (Dhruv 20:15): no pack_emits / pack_duties / layout identity / rule predictor in team mode; -AllowRules = labelled diagnostic
$zrx = 0
if ($Mode -in @("team","full")) {
  $zrArgs = @("$repo\tools\e2e\zero_rule_check.py", "--run-spec", "$Run\run_spec.json", "--out", "$Run\zero_rule.json")
  if ($AllowRules) { $zrArgs += "--allow-rules" }
  & $Py @zrArgs 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath "$Run\zero_rule.log"
  $zrx = $LASTEXITCODE }
# 2) Kit-free host preflight (pxr from omni.usd.libs in its own process only)
$oldPath = $env:PATH
$env:PYTHONPATH = "$repo;$UsdLib"; $env:PATH = "$UsdLib\bin;$oldPath"
& C:\isaac-sim\python.bat -m crossbot.agents.team.core.cafe_host --preflight-only --check-services --run-dir "$Run\live" --usd $Usd @hostBinds `
  --scenario $scenario --run-spec "$Run\run_spec.json" 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath "$Run\preflight.log" | Select-String -Pattern "^(PASS|FAIL)"
$pfx = $LASTEXITCODE
$ErrorActionPreference = "Stop"
$env:PYTHONPATH = $repo; $env:PATH = $oldPath
[ordered]@{ mode = $Mode; namespace = $Ns; head = $head; branch = $branch; dirty = $dirty; pushed = $pushed; services_exit = $svx; preflight_exit = $pfx; zero_rule_exit = $zrx
  cam_hz = $CamHz; cam_res = $CamRes; started = (Get-Date -Format o) } | ConvertTo-Json | Out-File -Encoding utf8 "$Run\run_header.json"
if ($svx -ne 0 -or $pfx -ne 0 -or $zrx -ne 0) { "PREFLIGHT_FAILED services=$svx host=$pfx zero_rule=$zrx; not launching"; exit 4 }
"PREFLIGHT_OK ns=$Ns head=$head"
if ($Mode -eq "preflight") { exit 0 }

# 3) visible host; it never sees the OpenRouter key
$key = $env:OPENROUTER_API_KEY; Remove-Item Env:OPENROUTER_API_KEY -ErrorAction SilentlyContinue
$hostArgs = @("-m", "crossbot.agents.team.core.cafe_host", "--run-dir", "$Run\live", "--usd", $Usd) + $hostBinds + @(
  "--scenario", $scenario, "--run-spec", "$Run\run_spec.json", "--follow-cam", $FollowCam, "--preflight-json", "$Run\live\preflight.json",
  "--cam-hz", "$CamHz", "--cam-res", $CamRes)
$h = Start-Process -FilePath "C:\isaac-sim\python.bat" -ArgumentList $hostArgs -WorkingDirectory $repo -PassThru `
       -RedirectStandardOutput "$Run\host.out.log" -RedirectStandardError "$Run\host.err.log"
"HOST_PID $($h.Id)"
# in-run tunnel monitor: drops/restores with sim time as run events (live\tunnel_events.jsonl) until the host exits
Start-Process powershell -WindowStyle Hidden -ArgumentList "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "$repo\tools\e2e\tunnel_monitor.ps1",
  "-Run", $Run, "-HostPid", "$($h.Id)" | Out-Null
if ($Mode -eq "host") { $key = $null; "host only (no teams); stop with: New-Item $Run\live\STOP"; exit 0 }

# 4) three teams, strict live bridge, no request/scenario/events; the key only in this process environment
$env:CROSSBOT_NEO4J_ENV = $MemoryEnv; $env:CROSSBOT_MEMORY_ENV = $MemoryEnv
$env:CROSSBOT_PLANNER_PROVIDER = "openrouter"; $env:CROSSBOT_G1_READY = "$Run\live\g1\ready.json"
$env:OPENROUTER_API_KEY = $key
$teamSpec = @{ xarm7_bimanual = "crossbot.agents.team.xarm:build_team"; g1 = "crossbot.agents.team.g1:build_team"; go2 = "crossbot.agents.team.go2:build_team" }
$routeOf = @{ xarm7_bimanual = "station"; g1 = "g1"; go2 = "go2_customer" }
[System.IO.File]::WriteAllText("$Run\params.json", $Params, [Text.UTF8Encoding]::new($false))
[System.IO.File]::WriteAllText("$Run\team_scenario.json", $TeamScenario, [Text.UTF8Encoding]::new($false))
$la = @("-m", "crossbot.agents.team.core.launch", "--backend", "live", "--live-dir", "$Run\live", "--live-route") + @($Teams | ForEach-Object { "$_=$($routeOf[$_])" }) + @(
  "--ns", $Ns, "--keep-ns", "--robots") + $Teams + @("--teams") + @($Teams | ForEach-Object { "$_=$($teamSpec[$_])" }) + @(
  "--request", $Request, "--params", "@$Run\params.json", "--scenario", "@$Run\team_scenario.json", "--layout-priors", "pack", "--trial-profile", $TrialProfile,
  "--planner-provider", "openrouter", "--timeout", "$Timeout", "--out", "$Run\teams")
if ($launchHasPredictor) { $la += @("--predictor", $Predictor) }
if ($DoneOffer) { $la += @("--done-offer", $DoneOffer) } elseif ($DoneTask) { $la += @("--done-task", $DoneTask) }
$l = Start-Process -FilePath $Py -ArgumentList $la -WorkingDirectory $repo -PassThru `
       -RedirectStandardOutput "$Run\teams_launcher.out.log" -RedirectStandardError "$Run\teams_launcher.err.log"
"LAUNCHER_PID $($l.Id)"
if ($Watchdog) {
  $w = Start-Process -FilePath $Py -ArgumentList @("$repo\tools\e2e\diag_watchdog.py", "--run", $Run, "--host-pid", "$($h.Id)", "--max-sim", "$MaxSim", "--stall", "$Stall", "--max-repeat", "$MaxRepeat") `
         -WorkingDirectory $repo -PassThru -WindowStyle Hidden -RedirectStandardError "$Run\watchdog.err.log"
  "WATCHDOG_PID $($w.Id)" }
Remove-Item Env:OPENROUTER_API_KEY; $key = $null
"started; stop with: New-Item $Run\live\STOP; then: $Py tools\e2e\cafe_evidence.py --run $Run\live --team $Run\teams"
