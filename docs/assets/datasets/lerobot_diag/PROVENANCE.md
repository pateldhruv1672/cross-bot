# LeRobot export diagnostics: provenance (2026-11-12, workstream `dataset`)

DIAGNOSTIC evidence only; none of these episodes is dataset content or will be uploaded.

| file | produced by | on |
|---|---|---|
| `qa_xarm-rgb.json`, `qa_xarm-rgbd.json`, `qa_g1-rgb.json`, `qa_g1-rgbd.json` | `tools/datasets/qa_lerobot.py` (LeRobot 0.7.0 LeRobotDataset) | Spark, `~/Dhruv/data/lerobot_diag/{xarm,g1}-{rgb,rgbd}` |
| `export_xarm_rgb.json`, `export_xarm_rgbd.json`, `export_g1_rgbd.json` | `tools/datasets/export_lerobot.py` (copy of `meta/crossbot_export.json`) | Spark |
| `gates.jsonl` | `export_lerobot.py --gate-only` with the stale-render check; `gates_before_stale_check.jsonl` is the earlier run | Spark |
| `loader_check_xarm.png`, `loader_check_g1.png` | source npz RGB vs LeRobot AV1 decode vs loader depth (jet colour map, per-image 1-99 % range; "exact" = bit-equal to source uint16) | Spark |
| `train_smoke_steps.txt`, `train_smoke_memory.txt` | `lerobot-train` log lines (step/loss/time/mem) and an nvidia-smi + MemAvailable 2 s monitor (peak of the training process only) | Spark, `~/Dhruv/data/lerobot_train_smoke/` |

Source episodes: laptop `C:/Users/Dhruv/robotics/wt/coffee-flow/runs/coffee_flow/{press_v1,flow_v3}/...`,
`.../datagen-pipeline/runs/datagen/pilot_v1/cup_place__handover_to_tray__0000__a1` (copied with scp to
`~/Dhruv/data/lerobot_diag/src/`, SHA-256 verified against their manifests), Spark `~/Dhruv/data/perception_validation_v3/...`
and `~/Dhruv/wt/g1-tray/runs/g1_tray/perceived_place_dev22/episodes/g1_tray_place_after_s0`.

Code provenance: the exports ran from the working tree on base `76ca8b2` (their `converter_commit` field shows that base)
before the stale-render gate check was added; the export/feature code is otherwise identical to the committed
`crossbot/datasets/lerobot_export.py`. The QA JSONs come from the committed `qa_lerobot.py` (worker pass first, spawn).
