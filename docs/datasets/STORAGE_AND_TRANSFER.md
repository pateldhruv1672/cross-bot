# Storage capacity and sustained-transfer protocol (v1, 2026-11-12 18:30 PT)

Decision (Dhruv 18:06): raw storage on network or Spark, **conditional on capacity and sustained-transfer checks**; no
deletion authorized. Failed-attempt retention / per-session cap: **UNDECIDED** (both scenarios shown, none chosen).

## Completed read-only checks (18:08 PT)
| machine | filesystem | size | used | free | notes |
|---|---|---|---|---|---|
| DGX Spark | /dev/nvme0n1p3 ext4 (local NVMe) | 3654 GB | 757 GB | **2712 GB** | `~/Dhruv/data` 43 GB (multitable 26 GB, collector_throughput 4 GB, press QA export 1 GB), HF cache 35 GB, worktrees 5 GB |
| laptop | C: NTFS (local) | 1877 GB | 1627 GB | **250 GB** | was 279.6 GB at 05:08 PT; recordings on disk: coffee-flow runs 5.7 GB, datagen runs 2.3 GB |
No network filesystem is mounted on either machine (no nfs/cifs/sshfs on the Spark; no mapped/SMB drives on the laptop).
"Network storage" therefore has no target yet; the Spark local NVMe is the available option.

## Forecast (proposal; assumptions explicit)
Measured raw recording size about 1.5-1.7 MB/frame (3 D435i rigs: RGB + raw/aligned depth). Press episodes 99-105 frames
(about 150-177 MB); multitable cup attempts 3-290 frames (13 KB to 490 MB). Proposed skill budget (lid parked):
press 120, pick 120, place under outlet 120, remove 110, open cup to tray 100 = 570 accepted episodes.

| scenario | press raw | cup-skill raw | total raw | fits Spark free (2712 GB)? |
|---|---|---|---|---|
| successes only | 18-21 GB | 450 x 0.29-0.49 GB = 130-221 GB | **150-240 GB** | yes; laptop (250 GB) only marginally |
| keep all failed cup attempts, yield 0.8, failures full length (worst case) | 18-21 | 276 GB | about 300 GB | yes |
| same, yield 0.5 | 18-21 | 441 GB | about 460 GB | yes |
| same, yield 0.2 | 18-21 | 1103 GB | about 1.1 TB | yes, 41 % of free |
| same, yield 0.05 (current multitable cup yield 2/45) | 18-21 | 4410 GB | about 4.4 TB | **no** |
Early refusals are tiny (3-frame failures, 13 KB), so measured failure-size distribution should replace the worst case
before the retention decision. Exports: RGB about 16 KB/frame (570 episodes under 3 GB); RGB-D about 0.88 MB/frame
(about 125 GB). Recording currently happens on the Spark (multitable collector), so most raw data never crosses the network.

## Bounded sustained-transfer protocol (proposal; NOT run)
Purpose: measure sustained laptop -> Spark throughput on the current Tailscale path for any laptop-recorded data.
Earlier short measurements: 2.1-2.8 MB/s (DERP relay sfo; no direct path: campus hard NAT on the Spark).
- **Quiet-window preconditions (all, checked immediately before start):** no `kit.exe` on the laptop and both laptop slots
  empty; Spark Isaac slot free or collector between stages with MemAvailable >= 42 GiB untouched (probe uses < 0.5 GiB);
  laptop free >= 60 GB; no other transfer running; coordinator go-ahead recorded in state.
- **Payload:** synthetic incompressible data only (`os.urandom`) generated in a new laptop temp directory,
  8 x 256 MiB = 2 GiB. Never raw recordings; `tools/datasets/stage.py` is NOT used (on hold).
- **Transport:** sequential `scp -o BatchMode=yes` to Spark `~/Dhruv/data/transfer_probe/<run_id>/`; record
  `tailscale status`/`netcheck` (direct vs relay) before and after; per-chunk start/end times.
- **Bounds / abort:** stop at 2 GiB or 20 min wall, on any precondition change (Isaac start, slot claim, MemAvailable
  < 42 GiB during collector windows, laptop CPU > 50 % from other processes), or on the first sha256 mismatch.
- **Verification:** sha256 of every chunk on both ends.
- **Outputs:** sustained MB/s (bytes / wall time), per-chunk p10/p50/p90, path type, hours per 100 GB at the measured
  rate; JSON in `docs/assets/datasets/transfer_probe/`.
- **Cleanup:** the probe directories hold only synthetic data created by the probe; keep them until the coordinator
  confirms, then remove only those directories.
- **Not covered:** Spark -> Hugging Face throughput (any HF write needs every pilot gate verified by the coordinator first).
