# G1 tray placement: final result (Dhruv decision 2026-11-25 17:00 PT)

The pre-registered dev32 Stage A placement gate **G3 FAILED**: placement x median **10.1 mm** against the unchanged **7 mm**
limit (13 training seeds; all 13 within 20 mm, x 6.0-18.2 mm). G1 (0/13 startup refusals) and G2 (grasp check 13/13) passed.
The limit is kept; nothing is waived or re-scored.

- Stage B (held-out seeds 25-34) was **not run** and will not be run under this protocol. Those seeds remain unused.
- Follow-ups were tried and are reported only as diagnostics, not as gate results:
  - dev33 `--place-arm-shift-max 0.035`: no effect (identical per-seed numbers; the 25 mm cap was never binding).
  - dev36 `--carry-height-servo`: G3 median 4.6 mm, but only as a side effect of a regressed carry (spill proxy > 1 on 7/13,
    full task 4/13, placement spread -7.9..+33.1 mm). Not a placement fix; not adopted.
- Diagnosed residual: the hand-FK tray estimate lags the true tray by about 6.6 mm (grasp slip/sag), and both existing
  corrections act on that biased estimate. A measured-tray correction needs per-robot perception (the current perception
  path supports one robot per batch). No further placement work is planned.

Evidence: docs/assets/g1_tray/dev32_stageA/{gate.json,evaluation_v3.json,PREREGISTRATION.md}, dev33_result.md, dev36_result.md.
