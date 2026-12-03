# Setup

## Current system: agent teams in the Isaac Sim café

**Machines.** A Windows laptop with an RTX 5080 runs Isaac Sim 6 with the window open and the team processes. An NVIDIA DGX Spark (GB10) runs the services below and the training jobs. Both are on one Tailscale network. Only one Isaac process runs per machine.

**Services on the Spark**

| Service | Port | Notes |
|---|---|---|
| Neo4j (memory canvas and EventLog) | 7687 | connection settings in `~/.crossbot/neo4j.env`; every run uses its own namespace (`test:agent_teams:<run>`) |
| Cosmos-Reason2 server | 8001 | prediction check and scene reasoning ([COSMOS_SERVING.md](COSMOS_SERVING.md)) |
| SAM 3 server | 18741 | bound to localhost on the Spark; the laptop reaches it with `tools/e2e/sam3_tunnel.ps1`; needs `SAM3_SERVER_KEY` |
| cuRobo planner, xArm station | 18754 | default of `run_xarm_team_live.ps1` |
| cuRobo planner, lowered café station | 18737 | `tools/curobo/start_cafe_planner.sh` |
| cuRobo G1 arms | 18745 | `crossbot/robots/g1/curobo_arms.py` ([G1_CUROBO_ARMS.md](G1_CUROBO_ARMS.md)) |

The planner services accept one client at a time and restart when it disconnects. Check them with `ss -ltn` on the Spark, not by opening a test connection.

**Laptop.** Python environment from `requirements-crossbot.txt` (the launchers default to `C:\Users\Dhruv\robotics\venvs\agent-teams`). The planner is Qwen3.5-35B through OpenRouter: set `OPENROUTER_API_KEY` in the shell that starts a run, never in a file.

**Launch**

```powershell
# Agentic xArm station (team mode); -Mode baseline runs the labelled fixed workflow instead
& .\tools\e2e\run_xarm_team_live.ps1 -Scene 60004 -Mode team
# Integrated café: preflight, host only, a subset of teams, or the full trial
& .\tools\e2e\run_cafe.ps1 -Run C:\path\to\run_dir -Mode preflight
# G1 + Go2 full teams against one café host
& .\tools\e2e\run_fullsystem.ps1 -Run C:\path\to\run_dir -Ns test:agent_teams:<name>
```

Stop a running host by creating `<run_dir>\live\STOP`. Each run folder holds the host and team journals, planner calls, skill commands and results, and 1x multi-camera video.

## Original bench setup (single xArm bench with simulated D435i cameras)

The rest of this document is the setup of the first testbed (2026-11-10), still used by `sim_node.py` and `bridge/`.

Two machines: the **RTX laptop** (Windows 11, Isaac Sim 6.0.1 at `C:\isaac-sim`) runs the simulator; the **DGX Spark** (Ubuntu 24.04 aarch64) serves the policy and stores data. Machine-specific values live in `bridge/config.json`; edit it first on a new pair of machines.

## 1. Network (both)

1. Install Tailscale on both machines and sign in to the same tailnet.
2. Put both Tailscale IPs in `bridge/config.json` (`laptop.tailscale_ip`, `spark.tailscale_ip`).
3. Check: `tailscale ping <other ip>`. A relayed (DERP) path works; expect ~2 MB/s for file copies.

## 2. Spark

```bash
git clone <this repo> ~/Dhruv/xarm_bimanual && cd ~/Dhruv/xarm_bimanual
bridge/spark/setup.sh
```

`setup.sh` is idempotent. It authorizes laptop keys from `bridge/keys/`, creates the inbox/dataset/checkpoint folders, builds `libalignment.so` with `-ffp-contract=off` and runs `tests/test_alignment.py`, and starts the Cloak-VLA checkpoint download if it is missing.

Use `/usr/bin/python3` for rclpy (a conda/Miniforge Python breaks it). `bridge/spark/ros_env.sh` sets ROS 2 Jazzy, domain 43 and a static peer for the laptop.

Cloak: clone upstream and apply the patches (see `integrations/cloak/README.md`), then `uv sync`. Extract the checkpoint so that a folder with `params/` and `assets/` exists under `checkpoint_dir`, create `<checkpoint_dir>/.complete`, and start `bridge/spark/serve_policy.sh`.

## 3. Laptop

First time only, before the repo is on the laptop: create the SSH key and add it to the Spark, or clone from GitHub.

```powershell
git clone <this repo> $env:USERPROFILE\robotics\xarm_bimanual
cd $env:USERPROFILE\robotics\xarm_bimanual
powershell -ExecutionPolicy Bypass -File bridge\laptop\setup.ps1
```

`setup.ps1` is idempotent and writes `bridge/local/setup_report.json`. Steps: Tailscale check; SSH key, pinned Spark host key and `Host spark` in `~/.ssh/config` (add the printed public key as `bridge/keys/<HOST>.pub` and rerun Spark setup); firewall rule for ROS 2 DDS from the Spark only; builds `alignment.dll` (zig via uvx, strict FP); installs msgpack into `bridge/local/pydeps` (Isaac's Python stays untouched); copies `openpi_client` from the Spark; creates the episodes folder.

## 4. Run

```powershell
# visible Isaac window, scripted demo, recorded
bridge\laptop\run_sim.ps1 --mode demo --record --seconds 20
# Cloak policy on the Spark drives the left arm
bridge\laptop\run_sim.ps1 --mode policy --arm left --prompt "pick up the red block" --record --seconds 30
bridge\laptop\stop_sim.ps1
bridge\laptop\push_episodes.ps1      # scp to Spark, Spark verifies every SHA-256
```

`run_sim.ps1` starts the node as a scheduled task in the interactive session (a plain background process would be killed when the calling shell exits). Log: `bridge\local\logs\sim_node.log`; status: `bridge\local\sim_status.json` and `/sim/status`.

Useful flags: `--preview-hz`, `--cloud-stride`, `--camera-workers`, `--realtime`, `--blocking-camera` and `--no-interp` (old behaviour, for comparison).

On the Spark: `bridge/spark/ros_check.py` checks topics; `bridge/spark/rviz_remote.sh` opens RViz with TF, previews and the three point clouds.

## Episode format

One folder per episode: `meta.json` (git revision, intrinsics, D435i profile, bench setup, DOF names, render lag), `steps.jsonl` (per step: render-time `T_world_cam` for colour and depth optical frames, gripper poses, joint positions, action), `frames/NNNNNN.npz` (`<cam>_rgb` uint8, `<cam>_depth_mm` uint16 in the depth frame, `<cam>_aligned_mm` uint16 in the colour frame) and `manifest.json` (SHA-256 of every file). Point clouds are derived from aligned depth with `pointcloud.py`; they are not stored separately.

## Known limits

- ~0.32x real time with three D435i rigs on the RTX 5080 laptop.
- ~1.3 MB per recorded frame; a 20 s episode takes ~4-5 min to push over the relayed link.
- Bench dimensions and camera poses are estimates from a photo until measured.

## GitHub sync

`tools/sync_github.sh` runs from the Spark's crontab every 15 minutes (`# cross-bot-sync`). It pushes `main` to `github.com/pateldhruv1672/cross-bot` with a deploy key that can write only to that repo (`~/.ssh/crossbot_deploy`, `Host github-crossbot`). Before committing local changes it waits until no changed file was edited in the last 2 minutes, regenerates the Cloak patches, runs the tests, and refuses large files or anything that looks like a secret. Log: `bridge/local/logs/sync_github.log`; last result: `bridge/local/sync_status.json`. Prefer explicit commits with real messages for real changes; the sync is a safety net.
