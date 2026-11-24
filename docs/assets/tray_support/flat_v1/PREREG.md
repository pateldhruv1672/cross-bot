# PREREGISTRATION: flat_v1 tray support, reset-only settling/contact fixture (NO robot, NOT RUN)

Registered before any physics run. Status: QUEUED behind existing resources (collector_throughput owns spark_isaac and
needs >= 42 GiB between its stages; issue #68 owns both laptop slots). No GPU/Isaac launch until those owners release
their claims, the slot is claimed by this workstream and live headroom is re-checked. One bounded run per backend per mode.

## Question
With `CROSSBOT_TRAY_SUPPORT=flat_v1`, does a cup released at the collider-derived start (crossbot.datagen.spawn_height,
0.75 mm clearance) at the outlet xy settle upright on the flat slab without initial penetration, on both PhysX backends?
This is a SUPPORT FIXTURE check only: it says nothing about grasping, placing, retrieval or cup-reliability success.

## Fixed inputs
* Code: integration/flat-tray-support at the commit that adds this file; harness `tools/datagen/spawn_height_sim_check.py
  --tray-support {flat_v1,native} --jitter-mm X,Y`. Asset hashes must equal `manifest.json` (D00154) and the D00864
  configs (`outputs_sha256`); D00512 hashes per `configs/assets/d00512.json` on integration/simready-cup-alternatives e0813b5.
* Backends: Spark CPU PhysX (MBP, TGS, CCD, 120 Hz); laptop RTX 5080 GPU PhysX (explicit GPU dynamics + GPU broadphase,
  multitable capacities). Settings read back and recorded; exactly one active physics scene asserted.
* D00864 cells: layouts L0, L1, R6 x scales 0.75, 0.80, 0.85, 0.90, 1.00 x fills empty/half/full x jitter (0,0) mm;
  plus jitter (+4,+4) and (-4,-4) mm for scales 0.75-0.90 (footprints stay inside the grid by geometry; verified by the
  spawn plan's support class before release, else counted as rejected).
* D00512 cells: the integration/simready-cup-alternatives V0 tray cells (P0 outlet xy, P1 14 mm out) x fills, run from a
  separate validation checkout merging integration/flat-tray-support with e0813b5, env flat_v1. No D00512 code is in this
  branch; if the merge conflicts or the harness cannot select flat_v1, D00512 is reported "not run (setup)".
* Reference: the same D00864 cells with `--tray-support native`, run FRESH in the same session (paired), labelled
  reference. Earlier spawn-height runs (sim_v5) are not pooled with these.

## Gates (per released cell; thresholds fixed now)
* G0 setup: one active scene; asset hashes match; every machine has customData tray_support == requested mode; removed/
  added collider lists equal manifest; world-spawn error <= 0.01 mm; each cup in its own cell's support column.
* G1 no initial penetration: rise <= 0.2 mm during the first 0.1 s.
* G2 settled tilt <= 1.0 deg at 2 s.
* G3 settled base height within 1.0 mm of the slab top (base = body origin + frame_base_z / config base_z_m).
* G4 xy drift <= 2.0 mm (spawn to 2 s).
* G5 at rest at 2 s: linear speed <= 1 mm/s, angular <= 2 deg/s (finite differences over the last two physics steps).
* G6 contact partners at 2 s: slab only. Requires a contact report in the harness; if absent at run time G6 is reported
  NOT EVALUATED (never as a pass).
* Rejected starts (spawn plan ok=False) are counted separately as invalid resets with reasons; expected: 1.00x at the
  outlet xy rejected by the body collider (9 per backend per mode at jitter 0).

## Decision rule and stop rule
flat_v1 support fixture PASSES on a backend only if every released D00864 cell meets G0-G5 (and G6 when evaluated).
Any G0 failure stops the run; the harness may be fixed (never thresholds, geometry or physics settings) and rerun once,
labelled attempt 2. G1-G6 failures are results: no retries, no tuning, no threshold change; report per cell.
A pass enables only: coffee integrating the verified asset version and preregistering a FRESH cup-reliability round.
No reliability or dataset-readiness claim follows from this fixture; flat_v1 episodes are a separate task distribution.

## Outputs
Per backend/mode JSON (`sim_check.json`), run logs (screened for OOM/render/PhysX errors), per-cell table, released vs
rejected counts, effective physics settings, and a report under /workspace/crossbot/reviews/.
