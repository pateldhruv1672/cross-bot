# Evaluation protocol v2: concurrent heterogeneous team in the coffee lab (predict, then coordinate)

Version 2.0, written 2026-11-24 05:00 PT, before any run of the conditions below. It amends, and does not replace,
`docs/eval/PROTOCOL_coffee_northstar.md` v1 (commit f5ee8e5), which stays the protocol for the single-chain study
(one xArm cell, one order). Reason for the amendment: on 2026-11-24 04:40 PT Dhruv approved new research questions
(cross-bot/thesis-299a/research-questions): robots work CONCURRENTLY and predict outcomes before coordination decisions.
Any later change gets a version number, a dated entry in section 10 and a rerun of every affected condition.

## 1. Questions

- RQ1: does predicting outcomes before coordination decisions improve concurrent team performance?
- RQ2: how good must the prediction be (rules vs LiLa-WAM vs multi-robot simulator lookahead)?
- RQ3 (team size, body swap, environment change) is out of scope for v2 except the optional 2 vs 3 robot point (section 6).

Primary metric (declared now): **team throughput = orders delivered per simulated hour.**

## 2. Team, environment, tasks

Isaac Sim 6.0.1 on the DGX Spark, coffee_lab, CPU PhysX, D00154 machine (`asset_fixes` must be non-empty in the run
log), D00864 open cup, `CROSSBOT_TRAY_SUPPORT=flat_v2`, cuRobo planner `:18735`. Three robots, each with its own runtime
process view (decentralized; no central planner), coordinating only through shared memory and the EventLog (#50):

| Robot | Body | Tasks it can claim (capability cards) |
|---|---|---|
| xArm cell | two xArm-7 arms, one cell agent | brew (cup to outlet, press, wait, cup to handover spot), cup to tray |
| G1 | humanoid | carry tray from the station to a guest table and back |
| Go2 | quadruped | check a guest table (approach, observe, report occupancy / empty cups) |

An episode is a stream of K = 4 orders arriving on a seeded schedule (inter-arrival uniform 20-60 s simulated) for
guest tables drawn from the scene. An order is delivered when its filled cup stands upright on a guest table reached by
the G1 with the tray (simulator truth, evaluation only). Episode ends when all orders are delivered or at the 15 min
simulated cap. Shared resources: machine outlet, handover spot, tray, the station-side G1 docking pose.

The concurrent scene, its order generator, the G1 and Go2 components and the team runner do not exist yet at this
version. Before the first v2 run, a v2.1 amendment will add (without changing sections 1, 3-8): the scene/order manifest
file and its sha256, component versions and cards, and the exact launch command. Runs before v2.1 is committed are
smoke checks only and are labelled `smoke`.

## 3. Seeds and scenes

- Development seeds 70000-70009 (decision-rule debugging, repair loop, calibration bins). Never reported as results.
- Test seeds 71000-71019 (20 episodes, 80 orders per condition). Every condition runs every test seed once (paired).
- Scene draws use the same SceneSampler families as the training data; indices are disjoint from training (max 788)
  and from protocol v1 (50000-61xxx). Order schedules are derived from the seed only, never from a condition.

## 4. Conditions

RQ1 (coordination policy; predictor for P4 = rules, the deployable default):

| ID | Condition | Decision at claim / resource / handover |
|---|---|---|
| P0 | claim-first-come (current default runtime) | first robot to claim wins; resources taken on request, waiters queue |
| P1 | fixed allocation | static role table (xArm brews and trays, G1 delivers, Go2 checks); FIFO per resource |
| P2 | peer discussion | S8 allocation protocol (branch from strategy S8): robots exchange bids by message before claiming |
| P3 | RoboHarness routing | faithful per-robot re-implementation (branch `crossbot/roboharness`): policy cards + memory similarity route each subtask; Memory Bridge chooses handoff state; no outcome prediction across robots |
| P4 | predict-then-coordinate | before each claim, wait/yield and handover choice, the robot scores its candidate actions with a predictor of success and completion time given teammates' current claims, picks the best expected throughput, then commits through claim/lease/fencing |

RQ2 (predictor inside P4; same decision points, same candidates):

| ID | Predictor |
|---|---|
| W0 | rules: env-pack rules + capability-card estimates (development history) + nominal durations |
| W1 | LiLa-WAM: light world action model predicts the outcome and duration of each candidate from current observations |
| W2 | multi-robot simulator lookahead, **privileged oracle tier**: imagination copies of the whole scene seeded from simulator truth roll ALL robots forward (teammates follow their current claimed task and component), one candidate per copy, to the end of the contested decision's horizon |

P4 = W0. A condition whose component or predictor is unavailable when it runs is reported NOT RUN; nothing is
substituted. Lookahead and learned predictors are used at decision points only, never every control tick.

## 5. Metrics

Primary: throughput (delivered orders per simulated hour) per episode.
Secondary: order success rate (delivered / arrived), robot idle time (s per robot-hour), resource conflicts (two robots
requesting the same resource while held), double claims (two accepted claims on one task; must be 0 by protocol),
failed handovers (offer not accepted or object not in the receiver's precondition state), collisions (robot-robot and
robot-environment contacts from the contact logger; tracking/tilt aborts and drops counted separately), decision time
(wall and simulated seconds per decision, including lookahead waiting), calibration of each predictor against the
executed outcome (Brier score, ECE with 10 equal-width bins), and for RQ2 the share of oracle gain recovered
(W1 - W0) / (W2 - W0) on throughput.

## 6. Analysis

- Paired by seed. Throughput: exact Wilcoxon signed-rank (paired, two-sided) for P4 vs each of P0-P3 and for W1 vs W0,
  W2 vs W0; effect = median paired difference with a bootstrap 95% interval (10,000 resamples, seed 0).
- Order success: per-order paired outcomes, exact McNemar; rates with Wilson 95% intervals.
- Holm correction across all secondary comparisons; the primary comparison (P4 vs P0 throughput) is uncorrected.
- Optional team-size point: P0 and P4 with 2 robots (xArm cell + G1) on the same seeds, reported separately.

## 7. Validity and stop rules

- Launch only with MemAvailable >= 25 GiB; abort below 12 GiB. Never stop training jobs or shared services.
- An episode is infrastructure-invalid on planner timeout, memory abort, GPU/render error lines in the Kit log, proxy
  machine. Rerun once; if it fails the same way, reported as invalid. Three consecutive invalid episodes stop the
  condition until the cause is fixed.
- Double claims > 0 in any condition: the episode is kept and reported, and the protocol defect is investigated.
- No component, parameter or threshold changes during a condition's test episodes; a change means rerunning that
  condition's full test set. Test seeds are never used for repair, tuning or predictor calibration.
- All test episodes reported, failures included. Development numbers are never reported as test numbers.
- Simulation only: objects are never welded or teleported in an evaluated episode. Imagination copies (W2) are seeded
  from simulator truth and are labelled as the oracle tier; the evaluated scene is never edited.

## 8. Relation to protocol v1

The v1 single-chain harness (capability cards, per-stage component choice, single-robot lookahead) is the per-robot
decision component inside P4/W2 for the xArm cell. v1 results, when run, are reported as the single-robot study and are
not pooled with v2.

## 9. Evidence

Raw runs on the Spark under `~/Dhruv/sim-eval/concurrent/<run>` (run log, decisions, EventLog dump, recordings);
screenshots to Storage `projects/cross-bot/sim-eval/concurrent/<run>/`.

## 10. Changelog

- 2.0 (2026-11-24): initial concurrent protocol.
