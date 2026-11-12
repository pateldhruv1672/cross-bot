# Laptop GPU-PhysX diagnostic replay of the multitable 1.00x cup cases: PRE-REGISTRATION

Workstream `laptop_cupcheck` (Mana chat 001794520584684d82f5536e92a4100ae33), assigned by the coordinator 2026-11-12 13:56 PT after
Dhruv asked why the RTX 5080 laptop was idle. Written and committed **before any case was run**. Diagnostic only: no training,
no dataset, no upload, no hardware motion, nothing relabelled as held-out.

## Question
The Spark multitable baseline (GB10, **CPU PhysX** MBP, 8 concurrent tables in one Isaac window) recorded 2 cup-task successes.
Do the cup failures change when the *same* cases are replayed one table at a time on the laptop RTX 5080 with **GPU PhysX**?
Which failures disappear (environment / physics backend / multi-table candidates) and which persist (planner / geometry)?

## Cases (fixed)
`cases.json` (sha256 `63182d922e31ddb3280ccec8c060b653e617be02d2b21bac24b2e9edb22b2a88`): **45** recorded cup cases =
every `cup_place` episode in the completed `summary.json` files of run_v3, run_v4, run_v5_right, run_v6_left
(table_to_spout 15 with 2 baseline successes, spout_to_handover 16, handover_to_tray 14).
`in_coordinator_39 = true` marks the 39 cases of the coordinator's 13:30 checkpoint (all except run_v6_left batches 7 and 8,
which completed later). Results are reported for both the 39-case subset and all 45. run_v1 (pre-fix diagnostic code) is excluded.
Each case keeps its original layout, table index (offset = `offsets(8)[table]`, rig seeds `1000+10*table+k`), Job
(task, variant, index -> seed, split) and fill override. Its baseline record (outcome, failure string, cup_start drift,
sampled object/fixture positions, code commit) is stored in the case.

## Code, assets, planner
- Code: branch `integration/laptop-cupcheck` @ `b250802faa9c0b65f442756b8a8ddcdcdf6cc61e` = multitable `bf3925889c9c4681de3b4df220516b37f7312cea`
  (transferred to the laptop as a git bundle; SHA verified on both machines) + one commit that only adds `--replay-cases/--replay-layout`
  to `tools/datagen/multitable.py` and Windows portability (meminfo via GlobalMemoryStatusEx, SIGUSR1 guarded, `CROSSBOT_MT_DEPS`).
  Experts (`collect.py`), planner client/service, gates, padding, sphere models, contact bands, seat tolerances, verifiers and targets are
  byte-identical to bf39258. Baseline episodes ran at 670b1e7 (run_v3), cec9976 (run_v4), 97f98a0 (run_v5_right, run_v6_left); the code
  difference between those and bf39258 outside docs is limited to `crossbot/datagen/multitable.py` (right-side mirroring), `tools/datagen/multitable.py`
  (visual-only partitions, planner timeout, layout options), the precheck tool and a test, none of which changes left-layout expert behaviour.
- Machine asset: real SimReady D00154 `espresso_visual` copied from the Spark multitable worktree; 68/68 files sha256-identical (no procedural proxy).
- Cup/lid: Spark `asset_cache/palatial` D00864 + `D00864_derived` (1.00x) + manifest, 16/16 files sha256-identical, used via
  `CROSSBOT_ASSET_CACHE=C:/Users/Dhruv/robotics/laptop-cupcheck-assets/palatial`. (The laptop's own pre-existing derived cup/lid USDs differ
  byte-wise from the Spark copies and are NOT used.) Scaled cups are not used.
- Planner: my own cuRobo service `:18761` started from my Spark worktree (same code/config as the baseline's `:18751`), 8G cap, bound to the Spark
  Tailscale IP; the laptop client connects over Tailscale. **Deviation from the assignment ("laptop cuRobo")**: cuRobo is not installed on the
  laptop (Windows); running the planner on the same GB10 hardware as the baseline removes planner-host numerics as a confound, so only the
  physics side changes. Shared `:18733`, multitable `:18751`, spark_isaac, the multitable and cup-reliability worktrees are not touched.
- Depth alignment backend: NumPy port (no compiled alignment.dll in the new worktree); rendering/recording only, not physics or planning.
- Greenlet from an isolated `--target` deps dir (Isaac's Python is not modified).

## Conditions
- **A (primary)**: laptop RTX 5080 Laptop GPU, Isaac 6.0.1 Windows, `--physics gpu`, ONE table per Isaac session, headless (rig cameras still
  rendered and recorded), one Isaac session per layout, the layout's cases in `cases.json` order. Layout order L0..L7, R0..R7.
- **B (conditional control, fixed rule)**: same as A but `--physics cpu` (MBP), run ONLY for cases whose A result differs from the baseline in
  outcome or failure stage. B separates the physics backend from the other changes (single table vs 8 tables, Windows/x86/RTX vs GB10 host,
  headless). B never replaces A.
- Both laptop Isaac slots are claimed for the whole run; one Isaac instance at a time.

## Metrics per case (from the collector's own summary/meta; no new verifier)
success (`ok`), failure string, failure stage (text before the first `:` plus the planning step), refusal category (fixed buckets below),
`cup_start` (spawn, pose at record start after 30 settle steps, drift_xy_mm, axis_to_outlet_mm), any `violation` in the failure (collision /
clearance / contact), tracking failures, sim_s, held_cup_accel summary, recorded frames, contact sheet.
Fidelity check: a case is **faithful** iff its sampled scene (all object and fixture positions) equals the baseline meta within 1e-6 m and
seed/split/index match. Non-faithful cases are reported separately and excluded from the paired comparison.

Refusal buckets (regex on the failure string, first match): `slide plan none` (plan slide in/out None), `gripper clearance` (gripper_clearance_violation),
`lift pose plan failed`, `approach pose plan failed`, `grasp set unreachable`, `lid lift plan none`, `lid grasp approach failed`,
`lid seat contact/containment` (plan lid seat: contact_violation), `lid align clearance` (held_clearance_violation), `lid not aligned`,
`lid not verified seated`, `to_tray descend`, `tracking error`, `exception other`, `success`.

## Paired classification (per faithful case, A vs Spark baseline)
`same` (same outcome, same bucket), `same outcome / different reason`, `fail -> success` (failure disappears), `success -> fail`.
Interpretation rules, fixed now: a bucket that recurs on GPU PhysX for the same case is classed **persistent (planner/geometry)**; a failure
that disappears on A and also on B is attributed to the **single-table / host** change, not GPU PhysX; one that disappears on A but not B is a
**physics-backend** candidate. When the cup pose at record start is identical on both backends (spawn drift 0) and the planner answer still
differs, the difference is labelled **planner nondeterminism**, not physics. n = 1 per case: counts only, no rates generalised, no significance.

## Integrity rules
- VRAM: nvidia-smi trace at 1 Hz per session. The collector scans the Kit log per batch for GPU/render/PhysX error lines; any case whose batch
  has >= 1 such line is **VOID** (label-free) and the collector stops that session. A void case may be rerun once in a fresh session, reported as such.
- No retries beyond the collector's existing per-attempt policy; no tuning; no change of padding, spheres, contact bands, seat tolerances,
  verifiers, targets; no attach/teleport; no scaled cups; planner timeout (180 s) aborts the session as in the baseline.
- Laptop and Spark results are never pooled; every table and figure is labelled with its physics backend.

## Infrastructure smoke (before this file, no case)
`--stage build --tables 1 --physics gpu --headless` (layout L0, press_button one_cup scene): 0 Kit error lines, physics p50 9.2 ms, render p50 28.4 ms.
