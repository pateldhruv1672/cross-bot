# Press multitable QA evidence (2026-11-12 14:00-14:40 PT, workstream `dataset`)

- Sources (read-only, never modified): Spark `~/Dhruv/data/multitable/{run_v3,run_v4,run_v5_right,run_v6_left}/batch_*/t*__press_button__*` (101 directories: 96 completed episodes + 5 in ABORTED run_v4/batch_006).
- `press_qa_per_episode.jsonl`: `tools/datasets/qa_press_multitable.py` v4 output (decision, reasons, notes, retained labels, split).
- `export_plan.json`, `lerobot_loader_qa.json`: local diagnostic export of the 86 accept candidates (`tools/datasets/export_press_qa.py`, rgb, LeRobot 0.7.0) at Spark `~/Dhruv/data/lerobot_press_mt_qa` (136 MB) and `tools/datasets/qa_lerobot.py` result. Not uploaded; label.episode keeps diagnostic=1, excluded=1.
- `full_suite_1c6e652.log`: corrected full DB-backed suite at exact 1c6e6523cae5b69432a9cd63ea354aaa9dcbd200 (clean detached checkout, effective endpoint bolt://127.0.0.1:7704 verified, 0 DB skips). `lerobot_tests_1c6e652.log`: LeRobot-venv dataset tests at the same SHA.
- Contact sheets viewed: run_v3/batch_000/t1 (L1, neighbour stations visible), run_v5_right/batch_000/t1 (R1), run_v4/batch_005/t5 (bird-eye black), run_v5_right/batch_006/t7 (right wrist blank frames 70-72).
