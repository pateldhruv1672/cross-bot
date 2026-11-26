# dev34 squat-lead-m diagnostic: 4mm lead makes it WORSE (null/negative result)

Seeds 16 and 20 only (not a 13-seed Stage A run; this was a quick 2-seed diagnostic per the 1.5h bound).
With --squat-lead-m 0.004 (vs default 0.010): BOTH seeds now fail, and by a DIFFERENT, worse mechanism:

- s16: "squat aborted: no measured descent for 1.5 s while commanded 11 mm (measured 6.7 mm)" -- a STALL abort
  (SquatMonitor.stall_s/stall_progress_m), not the prior drift abort.
- s20: same stall abort at 7.4 mm measured.

Both previously (dev32/dev33, lead_m=0.010 default) reached further: s16 failed on drift (10.1mm > 10mm, a
near-miss, but DID make progress), s20 failed on unload IK (2.28mm > 2mm). With a tighter lead the squat stalls
earlier and never even reaches the drift/unload failure points. Lowering lead_m is the wrong direction: a smaller
lead starves the command of the slack it needs to keep commanding forward while the body catches up, and the
monitor reads that as no progress and aborts sooner.

## Conclusion
This specific tuning (4mm) does not fix s16/s20 and should not be adopted. The new --squat-lead-m flag's default
(0.010) is unchanged, so nothing regresses; no limit was relaxed. Release failures (squat drift at s16, unload IK
at s20) remain open. The one tuning direction tried this cycle failed; a different lead value or a different
mechanism (e.g. loosening stall_s/stall_progress_m, which are also controller params not gates, or fixing the
unload IK step size) would need a fresh attempt, not yet done given the time bound.
