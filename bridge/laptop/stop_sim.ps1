# Stop the simulator node started by run_sim.ps1 (asks Kit to stop via the task; kills the python if still alive after 10 s).
schtasks /End /TN xarm_sim_node 2>$null | Out-Null
Start-Sleep 3
Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'sim_node\.py' -and $_.Name -match 'python' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue; "stopped pid $($_.ProcessId)" }
