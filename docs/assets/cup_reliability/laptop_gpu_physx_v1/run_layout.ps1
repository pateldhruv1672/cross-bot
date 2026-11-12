param([string]$Stage="batch",[string]$Layout="",[string]$Physics="gpu",[string]$Out,[string]$Cases="docs/assets/cup_reliability/laptop_gpu_physx_v1/cases.json")
$ErrorActionPreference="Continue"
Set-Location C:\Users\Dhruv\robotics\wt\laptop-cupcheck
$env:CROSSBOT_MT_DEPS="C:\Users\Dhruv\robotics\laptop-cupcheck-deps"
$env:CROSSBOT_ASSET_CACHE="C:/Users/Dhruv/robotics/laptop-cupcheck-assets/palatial"
$env:PYTHONUNBUFFERED="1"
New-Item -ItemType Directory -Force $Out | Out-Null
$vr = Start-Process -FilePath "nvidia-smi" -ArgumentList "--query-gpu=timestamp,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw","--format=csv","-lms","1000" -RedirectStandardOutput "$Out\vram.csv" -PassThru -WindowStyle Hidden
$vr.Id | Out-File "$Out\vram_logger.pid"
if ($Stage -eq "build") {
  & C:\isaac-sim\python.bat tools/datagen/multitable.py --stage build --tables 1 --physics $Physics --headless --port 18761 --planner-host 100.104.2.79 --out $Out *> "$Out\isaac.log"
} else {
  & C:\isaac-sim\python.bat tools/datagen/multitable.py --stage batch --replay-cases $Cases --replay-layout $Layout --physics $Physics --headless --port 18761 --planner-host 100.104.2.79 --out $Out *> "$Out\isaac.log"
}
"EXIT $LASTEXITCODE" | Out-File "$Out\exit.txt"
Stop-Process -Id $vr.Id -ErrorAction SilentlyContinue
