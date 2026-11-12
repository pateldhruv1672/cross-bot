# Round 2 evidence (2026-11-12 04:45-05:10 PT, workstream `dataset`), DIAGNOSTIC only

| file | what |
|---|---|
| `laptop_push_rgbd.json` | laptop `stage.py push` record (+ ledger lines): resume test, 2 chunks skipped, 254 MB sent, 2.4 MB/s, receipt |
| `receipt_diag000-rgbd.json` | receiver receipt on the Spark (tar SHA-256, 13 extracted files verified) |
| `qa_laptop_shard_rgbd.json` | LeRobotDataset QA on the Spark of the shard converted on the laptop (Windows) |
| `convert_spark_shard.json`, `merge.json`, `qa_merged_rgbd.json` | Spark shard, aggregate + recompress, QA of the merged dataset |
| `derp_and_zstd_probe.json`, `tailscale_diag.txt` | transfer route measurements and read-only Tailscale diagnosis |
| `smoke_xarm_rgbarm.txt`, `smoke_xarm_rgbdarm.txt`, `smoke_g1_pad64.txt` | lerobot-train step lines, memory, and the policy input_features logged by lerobot-train |
| `widen_report.json`, `g1_cap64_dims_check.txt` | widened SmolVLA tensors; G1 state/action dims through the policy |
| `gemma_access.txt` | gated tokenizer page and exact HTTP errors (no token contents) |

Sources: laptop `coffee-flow/runs/coffee_flow/{press_v1,flow_v3}`, `datagen-pipeline/runs/datagen/pilot_v1` (read only,
not deleted), Spark copies under `~/Dhruv/data/lerobot_diag/src`, `~/Dhruv/data/perception_validation_v3`, G1 dev22.
Training smokes ran in `systemd-run --user --scope -p MemoryMax=28G -p MemorySwapMax=0`, MemAvailable 37-41 GiB before
each run, no checkpoints saved, models discarded.
