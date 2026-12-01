param([int]$Scene=788,[string]$Name="",[int]$Port=18735,[int]$MaxTicks=400000,[string]$Tray="g1_flat")
# Generic xArm station primitives (look / pick / place / press) in a visible Isaac window on this laptop. The station waits
# for primitive calls in <out>\live\station\cmd (send them with tools\e2e\drive_primitives.py or the xArm team agent through
# the live bridge). Needs: ssh tunnel to the Spark for SAM 3 (18741) and the disposable memory Neo4j (7731); cuRobo
# planner and Cosmos-Reason2 over Tailscale (100.104.2.79:18735 / :8001); keys in ~\.config\crossbot. Claim
# cross-bot/state/parallelRun/laptopIsaacClaim before launching.
$ErrorActionPreference="Continue"
Set-Location (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))
if (-not (Test-Path envs\coffee_lab\assets\simready\espresso_visual)) { "missing espresso_visual asset (box proxy would be built)"; exit 2 }
if (-not $Name) { $Name = "prims_{0}_{1}" -f $Scene,(Get-Date -Format MMdd_HHmmss) }
$Out = "C:\Users\Dhruv\robotics\sim-eval\xarm-prims\$Name"; New-Item -ItemType Directory -Force "$Out\live\station" | Out-Null
$fix = '{"grip_until_settled": true, "grip_hold_margin": 0.1, "approach_plans": 5, "approach_ok_sum_deg": 450, "retreat_retry": true, "clear_arm_a": true, "plan_retry": 3, "lift_slowdown": 3.0, "descend_fallback": true, "place_extra_dz": 0.004, "place_yaw_retry": true, "travel_cap_deg": 450, "ik_rank_approach": true, "insert_slowdown": 3.0, "j7_travel_cap_deg": 360}'
$plan = '{"batch": 0, "tables": [{"layout": "L0", "task": "cup_place", "variant": "make_coffee", "index": ' + $Scene + ', "fill": null, "scale": 1.0, "fix": ' + $fix + ', "label": "scene ' + $Scene + '", "role": "real"}]}'
[IO.File]::WriteAllText("$Out\plan.json", $plan)
"HEAD $(git rev-parse HEAD) dirty=$((git status --porcelain | Measure-Object).Count) scene=$Scene tray=$Tray mode=primitives started=$(Get-Date -Format o)" | Out-File "$Out\run_header.txt"
$env:CROSSBOT_XARM_TRAY=$Tray   # g1_flat = G1 FLAT_TRAY (Dhruv 2026-11-26); fixture_v1 = labelled baseline
$env:PYTHONUNBUFFERED="1"; $env:CROSSBOT_TRAY_SUPPORT="flat_v2"; $env:CROSSBOT_FIDUCIALS="1"; $env:CROSSBOT_PERCEIVED="1"
$env:CROSSBOT_PRIMITIVES="1"; $env:CROSSBOT_LIVE_DIR="$Out\live\station"
if (-not $env:CROSSBOT_MEMORY_NS) { $env:CROSSBOT_MEMORY_NS = "xarm_prims_{0}_{1}" -f $Name,(Get-Date -Format MMddHHmmss) }   # unique per run (stale memory caused F11)
if (-not $env:CROSSBOT_COSMOS_URL) { $env:CROSSBOT_COSMOS_URL = "http://100.104.2.79:8001" }
# SAM 3 is required (Dhruv 2026-12-01): the station segments the cup with SAM 3 (127.0.0.1:18741). Check before Isaac starts; a
# failed preflight writes an EXIT line so a waiting team launcher ends instead of waiting for a station that never comes up.
& "tools\e2e\ensure_sam3.ps1"
if ($LASTEXITCODE -ne 0) { "EXIT $LASTEXITCODE $(Get-Date -Format o) SAM 3 preflight failed: Isaac not started" | Out-File "$Out\exit.txt"; exit $LASTEXITCODE }
& C:\isaac-sim\python.bat tools/datagen/multitable.py --stage batch --tables 1 --table-plan "$Out\plan.json" --layouts docs/assets/tray_support/flat_v1/mt_check/layouts.json --port $Port --planner-host 100.104.2.79 --physics cpu --then-tray --open-cup --max-ticks $MaxTicks --out $Out *> "$Out\isaac.log"
"EXIT $LASTEXITCODE $(Get-Date -Format o)" | Out-File "$Out\exit.txt"
# 1x multi-camera video (simulation time; 4x copy labelled) from the recorded frames, encoded after Isaac has exited
$ep = Get-ChildItem "$Out\batch_000" -Directory -ErrorAction SilentlyContinue | Select-Object -First 1
if ($ep -and (Test-Path "$Out\live\station\res")) {
  $who = if (Test-Path "$Out\team") { "goal-only xArm team via the core live bridge" } else { "DIAGNOSTIC: calls sent by a test driver (no planner)" }
  & C:\isaac-sim\python.bat tools/e2e/make_primitives_video.py $ep.FullName "$Out\live\station\res" "$Out\video" "$Scene" $who *> "$Out\video.log"
  "VIDEO $LASTEXITCODE $(Get-Date -Format o) $Out\video" | Out-File -Append "$Out\exit.txt"
} else { "VIDEO skipped: no recorded episode or results" | Out-File -Append "$Out\exit.txt" }
