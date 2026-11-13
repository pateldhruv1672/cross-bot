# Skill inventory evidence (2026-11-12 11:2x-11:4x PT, workstream `dataset`)

- `inventory_laptop.jsonl`: `tools/datasets/inventory_episodes.py` over laptop `wt/coffee-flow/runs`, `wt/datagen-pipeline/runs`, `xarm_episodes` (51 recordings), below-normal priority, read-only, every manifest file SHA-256 checked.
- `inventory_spark.jsonl`: same tool over Spark `data/lerobot_diag/src`, `data/perception_*`, `wt/g1-tray/runs` (18; 4 are copies of laptop recordings by manifest SHA-256).
- `press_skill_export_plan.json`, `press_skill_loader_qa.json`: diagnostic skill-clip export of the 5 press_v1 scenes on the laptop (LeRobot 0.7.0, Windows, PyAV) and `qa_lerobot.py` result. Local only, not uploaded; kept at laptop `C:/Users/Dhruv/robotics/lerobot_staging_diag/skills_press`.
- `press_siblings.txt`: press_v1 vs pilot_v3 comparison and the setup.json line-ending finding.
No recording was modified, moved or deleted.
