# dev32 protocol (PROPOSED, NOT RUN; needs coordinator approval)

## Seed ledger
This is a complete scan of every G1 tray run summary on the Spark (`seed_ledger.json`).

| Seeds | Use | Status |
|---|---|---|
| 0, 1, 2 | tuning since dev20; dev21 sweep (seed 0); training | training only |
| 3-7 | dev30 held-out | **spent** |
| 8-14 | dev31 held-out | **spent**: seed 8 is a spawn failure, 11 and 13 are placement failures, all kept as failures |
| 15-24 | training (train_diag31a, train_fix31b-e) | training only |
| ≥ 25 | never run | unused |

## Stage A: training re-check (not a verdict)
The cup physics change from the collider strip makes this check necessary.
- **Seeds:** 0, 1, 2, 15-24 (13 robots, one batch).
- **Code:** this head with its defaults (stripped mug collider, spawn check, staged insertion, grasp check) plus `--place-bias-x 0.014`.
- **Report:** spawn validity on every seed. Seed 20 is predicted to be valid now; it was ejected with the legacy collider.
- **Pre-stated gate for Stage B:**
  - no spawn refusal;
  - the grasp check passes on all grasped training seeds;
  - training R5 x median within ±7 mm.
- **If a gate fails:** stop and report. No tuning on held-out seeds.
- **Optional diagnostic:** 1 robot, seed 20, with `--legacy-mug-collider`. Expected: `scene_invalid` and no task motion, which confirms the check end to end.

## Stage B: held-out batch (pre-registered before launch)
- **Seeds:** **25-34**, 10 seeds, never run.
  - Seeds 26, 27 and 29 had handle-wall overlaps under the legacy collider. That is irrelevant after the strip; it is noted, not used for selection.
- **Code:** Stage A code and settings, frozen. Evaluator v3: grasp and scene refusals count as failures.
- **Criteria:** unchanged R0-R6, including the 20 mm limit and exact foot slip on every seed.
- **Execution:** one batch; no retries or tuning between seeds. `spark_isaac` only if free; 20 GiB cap, no swap; slot released after.
- **Report:** release and full per seed, separately.

## Known remaining limits
- Privileged inputs.
- dev22 cups.
- Carry clearance about 26 mm against 35 mm.
- Stop overshoot beyond the 25 mm arm shift (training seed 19).
- Training release failures (seeds 0, 1, 18).
- No pressure-relief hold.
