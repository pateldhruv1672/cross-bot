# Start the simulator node in the interactive desktop session (visible Isaac window) via a scheduled task, so it keeps
# running after the calling shell exits. Usage: run_sim.ps1 [sim_node.py args...]   e.g.  run_sim.ps1 --mode demo --record --seconds 20
$Repo = (Resolve-Path "$PSScriptRoot\..\..").Path; $Local = "$Repo\bridge\local"; New-Item -ItemType Directory -Force "$Local\logs" | Out-Null
$argsLine = ($args | ForEach-Object { if ($_ -match '\s') { '"' + $_ + '"' } else { $_ } }) -join ' '
$log = "$Local\logs\sim_node.log"
Set-Content -Encoding ascii "$Local\run_sim.cmd" "@echo off`r`ncd /d `"$Repo`"`r`npowershell -NoProfile -ExecutionPolicy Bypass -File `"$PSScriptRoot\isaac.ps1`" sim_node.py $argsLine > `"$log`" 2>&1"
Remove-Item "$Local\sim_status.json", $log -ErrorAction SilentlyContinue   # never let a caller read the previous run's log
schtasks /Create /TN xarm_sim_node /TR "`"$Local\run_sim.cmd`"" /SC ONCE /ST 23:59 /F /IT /RL HIGHEST | Out-Null
schtasks /Run /TN xarm_sim_node | Out-Null
"started sim_node ($argsLine); log: $log"
