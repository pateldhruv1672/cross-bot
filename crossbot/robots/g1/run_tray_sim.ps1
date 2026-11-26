# Visible G1 tray sim on the Windows RTX 5080 laptop (Isaac Sim 6.0.1 at C:\isaac-sim).
# Usage (from the repo root): powershell -File crossbot\robots\g1\run_tray_sim.ps1 --scenario turn --speed 0.15 ... [--video]
# Launch only while holding cross-bot/state/parallelRun/laptopIsaacClaim (one visible Isaac on the laptop at a time).
$repo = Resolve-Path (Join-Path $PSScriptRoot "..\..\..")
Set-Location $repo
$usd = $env:CROSSBOT_G1_REVO2_USD
if (-not $usd) { $usd = "C:\Users\Dhruv\robotics\assets\usd\g1_revo2\g1_revo2_pelvis_root\g1_revo2_pelvis_root.usda" }
$isaac = $env:ISAAC_SIM_PATH
if (-not $isaac) { $isaac = "C:\isaac-sim" }
& "$isaac\python.bat" crossbot\robots\g1\tray_sim.py --usd $usd @args
exit $LASTEXITCODE
