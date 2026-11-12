# S6 / E3 pre-registration

Committed BEFORE any held-out run (synthetic seeds 1000-1049; recorded `heldout` episodes). Design and definitions:
[`S6.md`](S6.md). Everything below is fixed; nothing is tuned on held-out data and no held-out run is repeated to
improve numbers.

## What was looked at before this commit (development, dev split only)

* Synthetic dev seeds 0-9 (all six scenarios): used to debug the harness and the containment rule. Two design changes
  came from dev: (1) the containment trigger accepts `VISIBLE_CLEAR` as well as `OCCLUDED` (a tight cover sits inside
  the occlusion tolerance of the hidden surface point) and requires the container to reach the object's height;
  (2) the diagnostic random-walk process-noise conditions, added after observing that main's static fusion loses
  moving objects. `MOTION_Q = 0.10 m/sqrt(s)` was set once from physical reasoning (1-sigma 4.5 cm per 0.2 s step) and
  never varied. No threshold of the main association (gate, appearance, ambiguity margin, missing_after) was changed.
* Recorded dev episodes (run_v4, 4 episodes): SAM 3 detections inspected on a contact sheet to fix concept phrases and
  frame stride (see `configs/experiments/e3_recorded_episodes.json`, `concept_note`, `stride_note`); harness smoke run.

## Conditions

Primary (paper diagram): `stateless`, `persistent`, `persistent+containment`.
Secondary diagnostics: `persistent+motion`, `persistent+containment+motion` (`process_noise_m_s = 0.10`).
Container concepts: synthetic `("grey cover",)` in the two cover scenarios, none elsewhere; recorded `("paper cup",)`.

## A. Synthetic bench (evidence class: synthetic bench)

* Scenarios (`crossbot/experiments/e3_object_memory.py` at this commit): occlusion, away_relocate, visible_move,
  identical_swap, cover_shuffle, cover_carry. Seeds 1000-1049 for every scenario (50 episodes each, as OCC4M's N=50);
  seed -> scene and noise streams are fixed (`default_rng([seed, 1])`, `[seed, 2]`), identical across conditions.
* Runner: `tools/experiments/e3_synthetic.py --split heldout`, one run, all 5 conditions x 300 episodes.
* Metrics: IDSW, FN, FP, MOTA, planar position error (median / p90 by state), PRA (0.05 m) overall and by state,
  final memory success, association ms per step. Match gate 0.10 m.
* Hypotheses and decision rules (paired episode bootstrap, 2000 resamples, seed 0, 95 % CI of the mean difference):
  * **H1** PRA on non-visible instants (occluded, out_of_view, contained; episodes that have any): persistent >
    stateless. Supported iff the CI of (persistent - stateless) excludes 0 and the mean difference >= 0.20.
  * **H2** ID switches per episode: persistent < stateless. Supported iff the CI of (stateless - persistent) > 0.
  * **H3** PRA on contained instants (cover_shuffle + cover_carry): persistent+containment > persistent. Supported iff
    the CI excludes 0 and the mean difference >= 0.10. Registered prediction from dev: NOT supported, because the
    moving cover itself loses its track identity under main's static fusion, so the edge points at a stale entity.
  * **H4** non-inferiority: containment does not raise the per-episode median planar position error of matched pairs
    by more than 5 mm (CI upper bound of (persistent+containment - persistent) < 0.005 m).
  * **D1** (diagnostic) PRA on contained instants: persistent+containment+motion > persistent+motion, same rule as H3.
  * **D2** (diagnostic) ID switches: persistent+motion < persistent (CI of the difference < 0).
  All per-scenario tables are reported whatever the outcome.

## B. Recorded simulation data (evidence class: recorded sim data, Isaac Sim + SAM 3, privileged GT for scoring only)

* Episodes: `configs/experiments/e3_recorded_episodes.json` `heldout` = all 15 `cup_place` episodes of
  `run_v5_right` and `run_v6_left` (Spark `~/Dhruv/data/multitable`), regardless of task outcome; `dev` = 4 run_v4
  episodes. Stride 6 (2.5 Hz), concepts `paper cup`, `cup lid`, SAM 3 image model via the shared server
  (127.0.0.1:18741, one request at a time), min score 0.4; detections cached once and reused by every condition.
* Camera sets: `all` (left wrist, right wrist, bird-eye) = primary; `wrist_only` = secondary (no static camera, more
  out-of-view time).
* Ground truth (scoring only): cup = `object_pose` + 0.05 m along its axis (mid-height); lid = `lid.pose` + 0.10 m
  (lid in the cup's scan frame). State per step from the recorded aligned depth: visible if the reference point is
  `VISIBLE_CLEAR` in any camera of the set, occluded if in view of any, else out_of_view. Containment ground truth is
  not available (no object is ever hidden inside a container in these episodes), so H3/D1 are not tested here.
* Tests (paired episode bootstrap as above, per camera set): **R1** PRA non-visible persistent - stateless; **R2**
  IDSW stateless - persistent; **RD2** IDSW (persistent+motion) - persistent. Reported as estimates with CIs; with 15
  episodes they are descriptive, not confirmatory.
* Limits stated in advance: visible-surface centroids vs object reference points (bias up to ~3-4 cm), camera RGB/depth
  offset sign defect (camera baseline review D1) and other-table objects in view are the same for every condition.

## Stop rules

* One held-out run per split. A crash caused by a harness bug is fixed in code only (no parameter change) and the
  whole split is rerun from scratch for all conditions; the crash is reported.
* If the SAM 3 server errors or becomes unavailable mid-run, stop, report the partial count and do not substitute
  another segmenter.
* No exclusion of episodes or frames after seeing results.
* Spark: MemAvailable checked before each heavy step; jobs in `systemd-run --user --scope` with MemoryMax and no swap.
