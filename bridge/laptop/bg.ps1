# Run an Isaac script in the background (visible window) with a log, so callers never block on Kit shutdown.
# Usage: bg.ps1 -Name probe_sync -Script tools\probe_sync.py [-Args '--async-off']   ->  log at bridge\local\logs\<Name>.log
param([Parameter(Mandatory=$true)][string]$Name, [Parameter(Mandatory=$true)][string]$Script, [string]$Args = '')
$Repo = (Resolve-Path "$PSScriptRoot\..\..").Path
$Logs = "$Repo\bridge\local\logs"; New-Item -ItemType Directory -Force $Logs | Out-Null
$Log = "$Logs\$Name.log"; Remove-Item $Log -ErrorAction SilentlyContinue
$cmd = "& '$PSScriptRoot\isaac.ps1' '$Script' $Args *> '$Log'"
$p = Start-Process powershell -ArgumentList @('-NoProfile','-ExecutionPolicy','Bypass','-Command',$cmd) -PassThru -WindowStyle Minimized
Set-Content "$Logs\$Name.pid" $p.Id
"started $Name pid=$($p.Id) log=$Log"
