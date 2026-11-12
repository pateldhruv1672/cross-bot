# Build alignment.dll (exact, strict-FP twin of libalignment.so) with Zig's C++ compiler via uvx; no Visual Studio needed.
$Repo = (Resolve-Path "$PSScriptRoot\..\..").Path; Set-Location $Repo
if ((Test-Path alignment.dll) -and ((Get-Item alignment.dll).LastWriteTime -gt (Get-Item alignment.cpp).LastWriteTime)) { "alignment.dll up to date"; exit 0 }
uvx --from ziglang==0.13.0 python -m ziglang c++ -O3 -ffp-contract=off -shared -target x86_64-windows-gnu alignment.cpp -o alignment.dll 2>&1 | Where-Object { $_ -match 'error' }
if (-not (Test-Path alignment.dll)) { throw 'alignment.dll build failed' }
"built alignment.dll"
