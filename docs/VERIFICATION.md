# Verification record

What has actually been checked, with numbers. Dates are 2026-11-11 unless noted.

| Item | Result | How |
|---|---|---|
| Depth alignment, C vs NumPy | 0 mismatching pixels over 12 randomized frames, on aarch64 (Spark) and x86-64 Windows (laptop) | `tests/test_alignment.py`; C built with `-ffp-contract=off` (FMA contraction had changed up to 6 of 407k pixels) |
| Point-cloud geometry | metric unprojection, invalid masking, stride, world transform, RGB packing correct | `tests/check_pointcloud.py` |
| Laptop runtime | rclpy (Jazzy, inside Isaac) OK; alignment backend C; valid depth 0.89 / 0.83 / 0.95 | `tools/probe_runtime.py` |
| Render lag | camera data after `app.update()` shows the previous update (79/79 samples matched lag 1). **Lag 1 vs 3 not yet disambiguated** (test pattern was periodic) | `tools/probe_sync.py` |
| Pilot recording | `ep_20261111_174308_demo_pilot`: 301 frames, 390 MB; centre-pixel back-projection lands on table (z≈0.900) and block top (≈0.95) | recorder + offline check |
| ROS 2 over Tailscale | `/clock`, `/tf`, joint states at ~3.4 Hz; previews decoded on the Spark; `/sim/command` acknowledged | `bridge/spark/ros_check.py` |
| Point clouds over Tailscale | all three received on the Spark in the world frame (2100 / 2451 / 6221 points at stride 8) | `/tmp` subscriber on the Spark |
| Episode transfer | 303 files, all SHA-256 verified; 372 MB in 221 s (1.68 MB/s) | `push_episodes.ps1` + `ingest.py` |
| Link | scp up 2.11 MB/s, down 2.71 MB/s (256 MB, checksums matched); RTT 18-24 ms via DERP relay | manual |
| Motion smoothness | 10 sim-s, same three-camera scene: old blocking loop 17.2 updates/s, p95 frame interval 97.4 ms; new loop 19.1 updates/s, p95 72.2 ms, max 155.6 ms. Better, not real time | `frame_timing` in `/sim/status` |
| Cloak xArm-7 embodiment | reset tips 2.47 mm from Robotiq tips; DROID-to-xArm retargeting median 1.78 mm, max 4.11 mm; mask overlay matches twin fingertips | `integrations/cloak` check scripts |
| Cloak checkpoint | downloaded to the Spark (`cloak_VLA.zip`, `pi05_droid.zip`, 84 GB total); **not yet extracted or served** | gdown log |

Not verified yet: policy-mode rollout with the real checkpoint, inference latency on the GB10, remote RViz session, wrist depth dropout cause.
