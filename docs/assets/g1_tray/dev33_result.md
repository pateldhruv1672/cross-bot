# dev33 result: arm-shift-cap raise had NO effect (honest null result)

Gate: FAILED, identical to dev32 Stage A. G1 0/13 refusals PASS, G2 13/13 PASS, G3 x median 10.1 mm FAIL (unchanged).
Per-seed dx_mm/dy_mm values are IDENTICAL to dev32 Stage A to one decimal place (seed 0: 8.8/-9.1; seed 2: 13.6/10.1;
seed 22: 18.2/-4.1; etc, all 13 seeds match). Raising `--place-arm-shift-max` from 25 mm to 35 mm changed nothing.

## Why: the hypothesis was wrong
`place_remaining_mm` was already `[0.0, 0.0, 0.0]` on every seed even at the 25 mm cap: the arm-shift correction was
never actually capped in this regime, so raising the cap is a no-op. dev32-prep's "25 mm cap: not implemented" note
referred to an EARLIER iteration (dev31-era data, before the predicted-settled-tray carry stop existed), not the
current pipeline.

## Real residual source (re-identified)
The arm-shift correction computes its target from `T_held` (FK of the commanded arm/wrist assuming a rigid,
no-slip grasp) versus the destination, and successfully drives `T_held` to match the destination almost exactly
(`held_fk_vs_priv_mm` ~ 11 mm, `place_remaining_mm` ~ 0). But `T_held` is NOT the true tray pose: dev32-prep already
measured (privileged, training-only) that the hand-FK estimate lags the actual tray by +5.4..+10.0 mm in x (median
6.6 mm) from grasp-time slip/sag. Driving the biased estimate to the destination still leaves the TRUE tray off by
about that sag amount. Neither correction mechanism touches this, because both operate on the same biased estimate.

## Why the sanctioned fix (retuning `--place-bias-x`) cannot fully close this alone
`--place-bias-x` is capped at `PLACE_BIAS_MAX_M = 0.015` (15 mm) in `crossbot/robots/g1/tray.py`, a hard bound, not a
flag. The current bias (14.0 mm) under-corrects by the observed 10.1 mm median; a linear re-tune would need roughly
14.0 + 10.1 = 24.1 mm, which exceeds the 15 mm cap. So retuning that one constant cannot reach the 7 mm gate by
itself; a second mechanism (e.g. a measured in-grasp sag estimate feeding the arm-shift target, not the bias) would
be needed, and any such estimate must come from training-time measurement, not a live privileged oracle.

## Status
Gate still FAILS. Stage B (seeds 25-34) remains unauthorized and unused. No limit relaxed. This dev33 attempt is
reported as a null result, not progress; reverting is not necessary since the flag defaults to unchanged behavior,
but the fix did not help and should not be presented as a candidate solution.
