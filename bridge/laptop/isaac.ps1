# Launch an Isaac Sim script from this repo on the Windows laptop with a visible window and ROS 2 (Jazzy, internal libs).
# Usage: powershell -ExecutionPolicy Bypass -File bridge\laptop\isaac.ps1 <script.py> [args...]
param([Parameter(Mandatory=$true)][string]$Script, [Parameter(ValueFromRemainingArguments=$true)]$Rest)
$ErrorActionPreference = 'Stop'
$Repo = (Resolve-Path "$PSScriptRoot\..\..").Path
$Cfg = Get-Content "$Repo\bridge\config.json" -Raw | ConvertFrom-Json
$Isaac = if ($env:ISAAC_SIM_PATH) { $env:ISAAC_SIM_PATH } else { $Cfg.laptop.isaac_sim_path }
$env:ROS_DISTRO = $Cfg.ros.distro; $env:RMW_IMPLEMENTATION = $Cfg.ros.rmw; $env:ROS_DOMAIN_ID = "$($Cfg.ros.domain_id)"
$Profile = "$Repo\bridge\local\fastdds_laptop.xml"
if (Test-Path $Profile) { $env:FASTRTPS_DEFAULT_PROFILES_FILE = $Profile; $env:FASTDDS_DEFAULT_PROFILES_FILE = $Profile }
$env:PATH = "$Isaac\exts\isaacsim.ros2.core\$($Cfg.ros.distro)\lib;$env:PATH"
$env:PYTHONUNBUFFERED = '1'
Remove-Item Env:CONDA_PREFIX, Env:CONDA_DEFAULT_ENV -ErrorAction SilentlyContinue
Set-Location $Repo
& "$Isaac\python.bat" (Join-Path $Repo $Script) @Rest
exit $LASTEXITCODE
