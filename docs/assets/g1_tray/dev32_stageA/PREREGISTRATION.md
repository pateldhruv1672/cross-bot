# dev32 Stage A: training re-check (pre-registration, written before launch)

Stage A is a training re-check, **not a verdict**. It decides only whether Stage B (held-out seeds 25-34) may run.

## Run 1: Stage A batch
- **Code:** `559f0ee`, pushed. The new defaults are on: the mug visual collider is stripped, the settle validity check is always on, and so is the grasp check. Staged insertion is used, with `--place-bias-x 0.014`. That value is a simulation calibration constant from training data, not a deployment input.
- **Seeds:** 0, 1, 2, 15-24. These are 13 training seeds.
- **Command:** `env G1_TRAY_MEM_GB=20 crossbot/robots/g1/run_tray_sim.sh --tray flat --scenario place --speed 0.15 --place-d 0.5 --variants after --payload-split support --payload-com layout --carry-clearance 0.035 --release-check --release-unload servo_tilt --tilt-step-cap 0.02 --tilt-margin torso --settle-still --retreat-dist 0.30 --release-squat 0.075 --cups-visual mesh --max-sim 80 --insertion staged --place-bias-x 0.014 --seed-list 0,1,2,15,16,17,18,19,20,21,22,23,24 --video --out runs/g1_tray/train_stageA32`

## Gate (all three must hold, unchanged; evaluated by `tools/g1_stage_gate.py` on the evaluator v3 output)
- **G1:** **0** startup (`scene_invalid`) refusals on the 13 seeds.
- **G2:** **the grasp check passes on every seed** (13/13).
- **G3:** **placement x median within ±7 mm**, taken over the seeds whose tray was placed (`tray_vs_dest_mm` present).

If any gate fails: stop and report. Nothing is adjusted, nothing is rerun, and Stage B does not run.
Release and full pass rates are reported for information only. They are not part of the gate.

## Run 2: one-robot legacy-collider diagnostic (not part of the gate)
- **Command:** `env G1_TRAY_MEM_GB=20 crossbot/robots/g1/run_tray_sim.sh --tray flat --scenario place --speed 0.15 --place-d 0.5 --variants after --payload-split support --payload-com layout --carry-clearance 0.035 --release-check --release-unload servo_tilt --tilt-step-cap 0.02 --tilt-margin torso --settle-still --retreat-dist 0.30 --release-squat 0.075 --cups-visual mesh --insertion staged --place-bias-x 0.014 --legacy-mug-collider --seed-list 20 --max-sim 12 --out runs/g1_tray/diag_legacy_seed20`
- **Expected:** seed 20 with the legacy red-mug collider is refused by the settle check (`scene_invalid`), with no approach and no task motion. Any other outcome is reported as found.

## Resources
- `spark_isaac` only if it is free; never preempt.
- MemAvailable ≥ 26 GiB; 20 GiB cap, no swap; the slot is released after each run.
- Exact foot slip is measured on every seed.
