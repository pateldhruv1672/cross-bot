# Preregistration: GR00T vs ACT vs cuRobo on the xArm cup-to-spout skill (S1)

Frozen before any run. Machine-readable copy: `configs/eval/groot_c2s_s1_prereg.json` (the launcher reads it).

**Question.** Does GR00T N1.7 (selective fine-tune, 22 demonstrations) complete the xArm cup-to-spout skill (S1) more often than ACT (delta targets, 22 demonstrations) and how close does either get to the cuRobo scripted expert, on unseen scenes?

**Task.** S1 `pick_cup_and_place_under_outlet` ("pick up the cup from the table and place it under the coffee outlet"). North Star harness condition C2, stage-isolated: the forced component runs S1 from the reset scene, the episode ends after S1 (--stop-after S1), no recovery attempt.

**Scenes and seeds.** 15 development scenes from `docs/eval/northstar/heldout_manifest.json`, never used for training or
selection, run as three launches of five tables: 60001, 60004, 60006, 60007, 60018 / 60021, 60029, 60035, 60036, 60040 /
60000, 60002, 60003, 60008, 60012. The scene index seeds the scene sampler, so every policy sees identical scenes.
GR00T: torch seed 0 at server start, reseeded with 0 + start number at each skill start. ACT and the expert are deterministic.

**Policies (15 episodes each, order GR00T, ACT, expert).**
| Policy | Component | Checkpoint / source | Serving |
|---|---|---|---|
| GR00T N1.7 | `groot.s1` | `run_20261126_0430_s3000/checkpoint-3000` (22 runs, tools/groot/data/crossbot_manifest_v1.json) | `tools/eval/groot_server.py`, one process, port 18800, execution horizon 8, statistics guard on |
| ACT | `act.s1_delta` | `cmp_v1/act_s1_t25_delta` (22 skill-1 episodes, delta targets) | `tools/eval/policy_server.py`, ports 18792-18796 |
| cuRobo expert | `expert.to_spout` | scripted, uses the true cup pose (privileged) | reference |

**Fixed conditions.** CPU physics, planner 100.104.2.79:18736, flat_v2 tray support, open cup, 5 tables per launch,
tick cap 800, Spark Isaac Sim (`~/Dhruv/IsaacSim/_build/linux-aarch64/release`, DISPLAY=:1), one Isaac process at a time.

**Success.** S1 rule_ok from the harness StageCheck after the component returns: cup xy within 25 mm of the spout, tilt < 15 deg, cup speed < 4 mm/s over one 15 Hz frame, left gripper < 0.15 (open). a learned skill ends when the same condition has held for 8 ticks and the commanded action has been still (< 2 mrad/tick) for 15 ticks, or at the 800-tick cap. success = rule_ok true at the end of S1; anything else is a failure, with its failure label (cap, condition lost, exception).

**Metrics.** Primary: successes out of 15 per policy. Secondary: final cup-to-spout distance, tilt, time to the end of S1,
cup knocked over or dropped, policy latency.

**Analysis.** Wilson 95% interval per policy; exact two-sided McNemar on the 15 paired scenes (GR00T vs ACT, GR00T vs
expert). Nothing is tuned after the first run.

**Reruns.** only after an infrastructure failure (Isaac crash, planner connection lost, policy server not listening); at most once per batch; the failed attempt is kept and reported. Policy failures are never rerun.

**Reporting.** 1x videos per episode, every fallback listed (non-forced decisions, recoveries, server errors, guard
overrides, privileged inputs), results table in the project state.
