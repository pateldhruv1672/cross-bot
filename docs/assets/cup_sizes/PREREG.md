# Cup size variants: pre-registered diagnostic batches (written before running)

Request: Dhruv 13:48 PT ("make the cup smaller 0.75x, have cups of diff sizes, 0.8x, 0.85x and 0.9x"), coordinator task
via chat 0017944815300400a3d435e43e64c10b001. Branch integration/cup-size-variants.

- ONE batch per machine side, 8 tables, cup tasks only, current planner/collector code, no gate/padding/band/tolerance/
  verifier/target changes, CPU PhysX (multitable recorder backend), D435i model unchanged (RGB-offset sign defect kept).
- Sizes balanced: every group of 4 tables runs the SAME task, layout, job index (scene seed) and fill at 0.75/0.80/0.85/0.90;
  the 1.00x result of that exact seed and layout already exists (baseline episode named in the plan).
- Groups: left: L0 table_to_spout (seed index 7048, empty), L6 handover_to_tray (7118, half); right: R0 spout_to_handover
  (8032, full), R7 table_to_spout (8023, full; the 1.00x baseline succeeded). handover_to_tray is left-only and
  spout_to_handover right-only (16 tables cannot hold 3 tasks x 4 sizes x 2 sides); table_to_spout runs on both sides.
- Outcome = the recorder's own verifier; failure mode = its failure string. Reported per size and group beside the 1.00x
  baseline (runs v3-v6: 2/39 cup successes). Diagnostic only: not training data, not evidence of planner fixes; sizes
  are never pooled with the 1.00x baseline.
- Stop rules unchanged (GPU/render/PhysX errors, >=2 tracking failures, MemAvailable < 4 GiB, planner timeout 180 s).
- Known differences from the baseline episodes: batch lighting draw (stage-wide, from table 0's scene), code commit.
