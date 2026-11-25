param([string]$Run, [int]$NServ=5, [int]$Port0=18792, [string]$Eps="396,352,116,52,132")
# Replay check (not a result): RECORDED dataset actions served in place of the policy, S1 stage-isolated, on the laptop RTX 5080. One Isaac instance.
$ErrorActionPreference="Continue"
$W="C:\Users\Dhruv\robotics\northstar-laptop"; Set-Location $W
$PY="C:\Users\Dhruv\robotics\crossbot_train\env\Scripts\python.exe"
function Log($m){ Add-Content "$Run\driver.log" "$(Get-Date -Format o) $m" }
$kit=@(Get-Process kit -ErrorAction SilentlyContinue).Count; $lt=@(Get-Process lerobot-train -ErrorAction SilentlyContinue).Count
$vram=[int]((& nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | Select-Object -First 1).Trim())
if ($kit -gt 0 -or $lt -gt 0 -or $vram -gt 1500) { Log "GPU not free: kit=$kit lerobot-train=$lt vram=$vram MiB; not launched"; exit 5 }
New-Item -ItemType File -Force "C:\Users\Dhruv\robotics\gpu-slots\laptop-gpu.claim" -Value "northstar training-scene check $(Get-Date -Format o)" | Out-Null
$servers=@()
for ($i=0; $i -lt $NServ; $i++) { $p=$Port0+$i
  $EP=($Eps -split ",")[$i]; $servers += Start-Process -FilePath $PY -ArgumentList @("tools/eval/replay_server.py","--root","C:/Users/Dhruv/robotics/crossbot_train/data/crossbot-serve100-rgb-train","--first-episode","$EP","--port","$p","--authkey-file","$Run\policy.key") -RedirectStandardOutput "$Run\server_$p.log" -RedirectStandardError "$Run\server_$p.err" -PassThru -WindowStyle Hidden
  Log "server :$p pid $($servers[-1].Id)" }
$ok=0; for ($t=0; $t -lt 60; $t++) { Start-Sleep 5; $ok=0; for ($i=0; $i -lt $NServ; $i++) { if (Select-String -Path "$Run\server_$($Port0+$i).log" -Pattern "REPLAY_SERVER_LISTENING" -Quiet -ErrorAction SilentlyContinue) { $ok++ } }; if ($ok -ge $NServ) { break } }
Log "servers listening $ok/$NServ"
if ($ok -lt $NServ) { $servers | % { Stop-Process -Id $_.Id -Force -ErrorAction SilentlyContinue }; Remove-Item "C:\Users\Dhruv\robotics\gpu-slots\laptop-gpu.claim" -ErrorAction SilentlyContinue; exit 6 }
$env:PYTHONUNBUFFERED="1"; $env:CROSSBOT_TRAY_SUPPORT="flat_v2"; $env:CROSSBOT_LAZY_PLANNER="1"; Remove-Item Env:CROSSBOT_MACHINE_POSE -ErrorAction SilentlyContinue
$NT=(Get-Content "$Run\plan.json" -Raw | ConvertFrom-Json).tables.Count
"HEAD $(git rev-parse HEAD) dirty=$((git status --porcelain | Measure-Object).Count) (lazy-planner + make_plan --group patches, uncommitted) tables=$NT machine=laptop-RTX5080 label='replay check, recorded actions, not a result' started=$(Get-Date -Format o)" | Out-File "$Run\run_header.txt" -Encoding utf8
$vr = Start-Process -FilePath "nvidia-smi" -ArgumentList "--query-gpu=timestamp,utilization.gpu,memory.used,memory.total","--format=csv","-lms","2000" -RedirectStandardOutput "$Run\vram.csv" -PassThru -WindowStyle Hidden
Log "isaac start tables=$NT"
& C:\isaac-sim\python.bat tools/datagen/multitable.py --stage batch --tables $NT --table-plan "$Run\plan.json" --layouts docs/assets/tray_support/flat_v1/mt_check/layouts.json --port 18735 --planner-host 100.104.2.79 --physics cpu --hold-s 2 --then-tray --open-cup --harness-config "$Run\harness.json" --out $Run *> "$Run\isaac.log"
"EXIT $LASTEXITCODE $(Get-Date -Format o)" | Add-Content "$Run\run_header.txt"
Log "isaac exit $LASTEXITCODE"
Stop-Process -Id $vr.Id -ErrorAction SilentlyContinue
$servers | % { Stop-Process -Id $_.Id -Force -ErrorAction SilentlyContinue }
Remove-Item "C:\Users\Dhruv\robotics\gpu-slots\laptop-gpu.claim" -ErrorAction SilentlyContinue
Log "done"
