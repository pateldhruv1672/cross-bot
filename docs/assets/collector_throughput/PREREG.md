# Collector-throughput A/B benchmark: pre-registration (v1)

_Written 2026-11-12 before any benchmark or probe run. Branch `integration/collector-throughput`, base
`integration/cup-size-variants@05d211c`, code `964e98e` (fixes) + this file. Requested by Dhruv 14:22 PT via the
coordinator chat. Analysis code: `tools/datagen/collector_throughput/bench_summary.py`, `compare_probes.py` (committed
before the runs)._

## Question
Do fixes A (continuous per-table packing), B (async D435i processing), C (drop the unused colour depth annotator)
together raise the multi-table collector's attempts/h and recorder successes/h on the Spark, without changing
episode outcomes, observations, the job/seed distribution or any gate? No number below is a result until measured.

## Fixed conditions (both arms)
- Spark GB10, `tools/datagen/multitable.py --stage batch`, 8 tables, layouts `L0..L7` (`layouts_v1.json`), CPU PhysX
  MBP, 3 D435i rigs per table (72 RTX render products in baseline), partitions on, visible window (as the measured
  `run_v3..v6` collection).
- Jobs: `docs/assets/collector_throughput/job_list_bench_v1.json` (committed, regenerable by `make_job_list.py`):
  6 generations x 8 tables = 48 jobs, TRAIN split only (`--require-split train` refuses otherwise), the six press
  variants (7 each) + `cup_place/table_to_spout` (6), cup scale 1.00x, fills by the `assignment()` rule. No held-out
  seeds, no cup sizes, no other skills.
- Own cuRobo (`run_planner.sh <port> 14G`, port 18790; never 18733/18751), started fresh per run and stopped after.
- Isaac in `systemd-run --user --scope -p MemoryMax=48G -p MemorySwapMax=0`; `--min-avail-gib 12`;
  `--planner-timeout-s 180`.
- `--instrument` (fix D) ON in both arms: it only measures (planner call bytes on the wire are identical to the
  uninstrumented client: unit test `test_instrumented_call_same_wire_bytes_and_record`), and without it the baseline
  has no planner/record/busy numbers. Deviation from the literal "baseline flags off": D is measurement, A/B/C are off.

## Arms
| Arm | Flags |
|---|---|
| BASE | `--pack barrier --instrument --job-list job_list_bench_v1.json --require-split train` |
| TREAT | BASE flags with `--pack continuous --light-epoch 0 --async-depth --async-depth-queue 3 --drop-color-depth-annotator` |

`--light-epoch 0` = one stage-wide lighting draw for the whole run (generation 0's lowest-table draw). This is the
one property of A that changes recorded observations (the light of generations 1..5). It does not affect experts
(privileged state only) and is recorded per episode (`meta.multitable.packing`). Treated as a declared condition of
this benchmark, NOT approved for collection (see "Decisions" in the report).

## Order and repeats
Interleaved: BASE r1, TREAT r1, BASE r2, TREAT r2, BASE r3, TREAT r3, as long as `spark_isaac` is free; at least one
of each. Each run is a fresh Kit launch. A run voided by a stop rule is reported and not replaced by a retry under
the same label (a replacement gets the next label).

## Acceptance probes (before the benchmark, same slot)
1. **A untouched-table invariance**: `--stage probe --probe invariance`, 8 tables, 600 ticks, reset tick 240:
   one run with `--probe-reset table0` (real packed refill path), two with `none`. PASS iff for every table 1..7 the
   max per-tick state delta (arm q/qd, machine q, object poses) after the reset tick between reset and control runs is
   <= the max delta between the two control runs (the run-to-run floor). FAIL blocks TREAT runs (A would perturb
   other tables) and is reported.
2. **C render equality**: `--stage probe --probe render`, job list gens 0, 8 tables, 96 ticks (12 record ticks),
   two runs with the annotator, two without. Report sha256 equality of rgb/truth/right per (frame, rig) across
   configs next to the same-config floor. C is "observation-neutral" iff cross-config identity rate >= the floor.
3. **B fixture** (done offline, no Isaac): `fixture_check.py` on recorded `run_v5_right/batch_000/t0__press_button__power__8000__a0`.

## Metrics (bench_summary.py; nothing estimated, missing = null)
- attempts/h and recorder successes/h (overall and per skill) over collection wall = first `batch_play`/`epoch_play`
  to `run_done`; also incl. launch+build (`launch.json` to `run_done`).
- physics / render / round seconds (sums), record_write seconds, planner wall and service `_s` seconds, planner calls,
  timeouts; table-busy fraction (tick-weighted).
- MemAvailable minimum, swap used (launch, max), Kit/PhysX/render error lines.
- Per-seed outcome agreement (same table + job name) TREAT vs BASE, next to BASE vs BASE (floor); recorded trajectory
  deviation (max |q| and object position difference over common record steps).

## Decision rules (fixed now)
- Report every run's numbers. A speedup is claimed only as the measured ratio of TREAT/BASE attempts/h per repeat
  pair; "consistent speedup" only if every TREAT run exceeds every BASE run with >= 2 runs per arm. With 1 run each it
  is a single-pair measurement.
- Outcome equivalence is claimed only if TREAT-vs-BASE disagreements are not more than BASE-vs-BASE disagreements.
  Otherwise the disagreeing episodes are listed and A is not recommended for collection.
- Successes/h are recorder labels, not QA-valid episodes; no training/QA claim.

## Stop rules (any run)
Any Kit/PhysX/render error line in a batch summary or probe; MemAvailable < 12 GiB; swap used > launch value + 0.5 GiB
(watcher in `run_bench.sh` stops our own Isaac); planner timeout (aborts the run); any refusal by `run_bench.sh`
preconditions (MemAvailable >= 30 GiB at launch, no other Isaac process, port free). Stop = end the benchmark, release
the slot, report.

## Resource rules
Claim `spark_isaac` only when the state slot is empty AND no Isaac/kit process runs AND MemAvailable >= 30 GiB; one
heavy Isaac at a time; release between stages and when done. No laptop runs. No uploads, training, hardware,
gate/verifier changes or held-out seeds.

## Amendment 1 (2026-11-12 15:28 PT, before any valid probe or benchmark run)
`probe_inv_reset` (first A invariance launch, 15:24 PT) was stopped by the run_bench.sh watcher 25 s after launch:
MemAvailable fell from 33 GiB at launch to 12.47 GiB during Kit start-up (8 tables, headless) + planner start, below
the 12 GiB stop floor margin (watch.log). VOIDED; it produced no probe data. Other Spark loads at the time: vLLM
52 GiB GPU (unified), SAM3, cuRobo :18733, a coffee kin_dryrun, dataset LeRobot exports, three Neo4j test DBs.
Change: the launch precondition is raised from MemAvailable >= 30 GiB to >= 42 GiB (`MIN_LAUNCH_GIB`). Stop rules,
arms, jobs and metrics are unchanged. Re-runs use new labels (`*_b`).

## Amendment 2 (2026-11-12 ~16:55 PT, after the A probes, before any benchmark run)
Probe result (`seq_v1`, 16:37-16:49, kit errors 0/0/0): two no-reset runs were bit-identical (floor 0.0). The
table-0 reset run diverged on EVERY other table from the reset tick on: ~1e-6 at tick 240 growing to <= 6e-4
(largest in gripper joint velocities) by tick 599. Table 1's apparent 1.34 delta is a quaternion sign flip of a resting
cup (q and -q are the same orientation; the metric is now sign-invariant, raw value kept in the output). Gate result:
**A as built FAILS untouched-table invariance**; per the pre-registration TREAT (with A) was not run.
PhysX documents the mechanism: without `enableEnhancedDeterminism`, adding actors can change the simulation of other
actors that do not interact with them. Added `--enhanced-determinism` (default off; PhysX scene flag, recorded in meta).
It is a physics configuration change, so results with it are a separate condition from the current baseline.

Revised sequence (`run_sequence2.sh`, same stop rules, launch headroom, jobs and metrics):
1. A invariance trio again with `--enhanced-determinism` on all three runs. PASS rule unchanged (post-reset delta of
   every untouched table <= floor, sign-invariant orientation).
2. C render probes (unchanged, 2+2).
3. Benchmark arms, interleaved per repeat, 2 repeats (3rd only if the slot is still uncontested):
   - BASE: unchanged.
   - BC: BASE + `--async-depth --async-depth-queue 3 --drop-color-depth-annotator` (barrier mode; B and C do not
     depend on A).
   - only if step 1 PASSES: BASE_ED = BASE + `--enhanced-determinism`; TREAT_ED = BC + `--pack continuous
     --light-epoch 0 --enhanced-determinism`. A's speedup = TREAT_ED vs BASE_ED (same physics config); ED's cost =
     BASE_ED vs BASE. If step 1 FAILS, A is reported as not invariant and no A arm runs.

## Amendment 3 (2026-11-12 ~17:30 PT, environment fix; no valid benchmark run yet)
`seq_v2/base_r1` (BASE, no fixes) failed 7/8 presses with TrackingError and no D00154 asset fixes in its build log:
the new worktree lacked the UNTRACKED `envs/coffee_lab/assets/simready/espresso_visual` (D00154 mesh), so the
collector used the procedural proxy machine (known Spark finding, multitable blockers (3)). VOIDED as an environment
mismatch, not a result. The directory (68 files) was copied from `~/Dhruv/wt/cup-size-variants` (aggregate sha256 of
the sorted per-file sha256 list identical in both trees); run_bench.sh now refuses without it. All earlier probes
(seq_v1, seq_v2 inv/render) also ran on the proxy machine: they are kept as supporting evidence about the reset
mechanics/RTX noise but are repeated with the real mesh in `seq_v3`:
1. A invariance trio (reset, none, none), no ED (ED showed no effect on the perturbation in seq_v2).
2. Diagnostic decomposition of the refill path, one run each against the same controls: `views` (new tensor views
   only), `prims` (USD prim reset only), `writes` (joint-state writes through existing views only). Diagnostic only;
   it does not change the A gate.
3. C render probes 2+2.
4. Benchmark rep 1..2: BASE, BC (A arms only if step 1 passes).
