param([Parameter(Mandatory=$true)][string]$Run, [Parameter(Mandatory=$true)][ValidateSet("groot","act","expert")][string]$Policy,
      [string]$Scenes="60001,60004,60006,60007,60018", [int]$Port0=18800, [string]$ActServerJson="")
# STAGED. Stage-isolated S1 (cup to spout) comparison on the laptop RTX 5080, visible Isaac, ONE Isaac instance, same dev
# scenes for every policy (protocol C2, --stop-after S1): groot = GR00T N1.7 servers on the Spark reached through an ssh
# tunnel on 127.0.0.1:Port0..; act = ACT s1 delta servers started here from -ActServerJson (tools/eval/policy_server.py);
# expert = cuRobo scripted expert (expert.to_spout). Run from a worktree of crossbot/groot-c2s-eval that has the gitignored
# envs/coffee_lab/assets copied in. Before launching: laptopIsaacClaim read/write/re-read, kit.exe count 0, GPU free.
$ErrorActionPreference="Continue"; $W=(Get-Location).Path
$PY="C:\Users\Dhruv\robotics\crossbot_train\env\Scripts\python.exe"
New-Item -ItemType Directory -Force $Run | Out-Null
function Log($m){ Add-Content "$Run\driver.log" "$(Get-Date -Format o) $m" }
if (-not (Test-Path "$W\envs\coffee_lab\assets\simready\espresso_visual")) { Log "assets missing in $W (proxy machine would be built); not launched"; exit 7 }
$kit=@(Get-Process kit -ErrorAction SilentlyContinue).Count
$vram=[int]((& nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | Select-Object -First 1).Trim())
if ($kit -gt 0 -or $vram -gt 1500) { Log "GPU not free: kit=$kit vram=$vram MiB; not launched"; exit 5 }
$NT=($Scenes -split ",").Count
switch ($Policy) {
  "groot"  { $extra=@("--mode","C2","--enable","groot.s1","--force","S1=groot.s1","--stop-after","S1","--policy-port",$Port0,"--policy-ports-per-table","--authkey-file","$Run\policy.key")
             for ($i=0; $i -lt $NT; $i++) { if (-not (Test-NetConnection 127.0.0.1 -Port ($Port0+$i) -InformationLevel Quiet)) { Log "tunnel port $($Port0+$i) closed; not launched"; exit 6 } } }
  "act"    { $extra=@("--mode","C2","--enable","act.s1_delta","--force","S1=act.s1_delta","--stop-after","S1","--policy-port",$Port0,"--policy-ports-per-table","--authkey-file","$Run\policy.key")
             $servers=@(); for ($i=0; $i -lt $NT; $i++) { $p=$Port0+$i
               $servers += Start-Process -FilePath $PY -ArgumentList @("tools/eval/policy_server.py","--config",$ActServerJson,"--port","$p","--authkey-file","$Run\policy.key") -RedirectStandardOutput "$Run\server_$p.log" -RedirectStandardError "$Run\server_$p.err" -PassThru -WindowStyle Hidden }
             $ok=0; for ($t=0; $t -lt 60; $t++) { Start-Sleep 5; $ok=@(0..($NT-1) | ? { Select-String -Path "$Run\server_$($Port0+$_).log" -Pattern POLICY_SERVER_LISTENING -Quiet -ErrorAction SilentlyContinue }).Count; if ($ok -ge $NT) { break } }
             if ($ok -lt $NT) { $servers | % { Stop-Process -Id $_.Id -Force -ErrorAction SilentlyContinue }; Log "ACT servers $ok/$NT; not launched"; exit 6 } }
  "expert" { $extra=@("--mode","C2","--force","S1=expert.to_spout","--stop-after","S1") }
}
& $PY tools/eval/northstar/make_plan.py --scenes $Scenes --run-dir $Run @extra *>> "$Run\driver.log"
New-Item -ItemType File -Force "C:\Users\Dhruv\robotics\gpu-slots\laptop-gpu.claim" -Value "groot-c2s S1 compare $Policy $(Get-Date -Format o)" | Out-Null
$env:PYTHONUNBUFFERED="1"; $env:CROSSBOT_TRAY_SUPPORT="flat_v2"; $env:CROSSBOT_LAZY_PLANNER="1"; Remove-Item Env:CROSSBOT_MACHINE_POSE -ErrorAction SilentlyContinue
"HEAD $(git rev-parse HEAD) dirty=$((git status --porcelain | Measure-Object).Count) policy=$Policy scenes=$Scenes started=$(Get-Date -Format o)" | Out-File "$Run\run_header.txt" -Encoding utf8
& C:\isaac-sim\python.bat tools/datagen/multitable.py --stage batch --tables $NT --table-plan "$Run\plan.json" --layouts docs/assets/tray_support/flat_v1/mt_check/layouts.json --port 18735 --planner-host 100.104.2.79 --physics cpu --hold-s 2 --then-tray --open-cup --harness-config "$Run\harness.json" --out $Run *> "$Run\isaac.log"
"EXIT $LASTEXITCODE $(Get-Date -Format o)" | Add-Content "$Run\run_header.txt"
if ($servers) { $servers | % { Stop-Process -Id $_.Id -Force -ErrorAction SilentlyContinue } }
Remove-Item "C:\Users\Dhruv\robotics\gpu-slots\laptop-gpu.claim" -ErrorAction SilentlyContinue
Log "done"
