> Historical record, moved from `docs/thesis/RESEARCH_QUESTIONS.md` on 2026-12-03. Relative links in it point to their original locations.

# Thesis research questions

_Approved 2026-11-24. Supersedes the earlier "Cognitive Portability" framing in the abstract proposal; that question is now RQ3._

**Title:** Predict, Then Coordinate: Decentralized Heterogeneous Robot Teams that Choose Who Does What, and Where to Hand Over
(optional subtitle: cognitive portability across embodiments)

## Setting
N robots with different bodies (xArm-7 station, G1, Go2, R1Pro) work CONCURRENTLY on a stream of tasks in a shared environment, with no central planner. They coordinate through shared memory and the durable EventLog on: allocation (who claims which task now), shared resources (tray, handover spot, machine outlet, doorways; no two robots act on the same thing), and handovers (where and in what state work passes between bodies).

## Contribution
Before committing to a coordination decision (claim, wait/yield on a resource, hand over here), each robot predicts its outcome using its own body-tagged experience and a world model that accounts for what teammates are currently doing; the decision is then made safe by the claim/lease/fencing protocol. Prior work coordinates without outcome prediction (DynaHMRC 2606.14882, CHORUS 2606) or predicts/hands over within one robot (RoboHarness 2607.18060, North Star HiPhys-RSI).

## RQ1 Coordination with prediction
Does predicting outcomes before coordination decisions improve concurrent team performance?
- Baselines: claim-first-come (current default), fixed allocation, peer discussion (S8), RoboHarness-style routing per robot (faithful re-implementation, branch crossbot/roboharness).
- Primary metric: team throughput (tasks completed per hour). Secondary: success rate, idle time, resource conflicts, double claims, failed handovers, collisions.

## RQ2 How good must the prediction be?
Rules only vs light learned world model (LiLa-WAM) vs multi-robot simulator lookahead (oracle: seeded from simulator truth, rolls teammates forward too).
- Metrics: throughput, success, share of oracle gain recovered = (learned - rules)/(oracle - rules), Brier score and calibration error, decision time.

## RQ3 Scaling and transfer
- Team size 2 -> 3 -> 4+: throughput vs conflicts, same baselines.
- Body swap: new robot type joins mid-run (e.g. xArm-7 joins BEHAVIOR R1Pro team).
- Environment change: coffee_lab -> BEHAVIOR, same code.
- Metrics: retained performance, lines of code changed (target 0), capability violations, usefulness of shared memory for the new body.

## Concurrency in each environment
- Coffee lab: several orders at once; xArm arms brew/fill in parallel, G1 delivers tray while xArm prepares next cup, Go2 checks guest tables. Contested: tray, handover spot, outlet.
- BEHAVIOR: 2-3 R1Pro split a task across rooms concurrently; handover only when one cannot reach.

## Platform (not headline contributions)
Memory canvas, decentralized runtimes (#58), EventLog leases/fencing (#50), capability cards, North Star program self-repair, ACT/LiLa-WAM skills. Supporting and negative results kept: S12 code agents 6/15 vs recipes 13/15; S13 attribution 0.786 vs 0.90; A4 stranded task.

## 299A vs 299B
- 299A: RQ1 + RQ2 in coffee lab with 3 concurrent robots (xArm cell, G1, Go2) in Isaac; preregistered protocol; ACT baseline; first team-size point (2 vs 3) if time allows.
- 299B: RQ3 in full (team sizes 2-4+, body swap, six BEHAVIOR tasks multi-robot); real robots.

## Biggest technical risk
Multi-robot simulator lookahead must roll all robots forward together; used only at decision points.

## Statistics
Primary metric declared before runs; paired same-seed comparisons (exact McNemar for success, paired tests for throughput), Wilson CIs, Holm correction for secondary comparisons.


## Abstract (draft)

**Predict, Then Coordinate: Decentralized Heterogeneous Robot Teams that Choose Who Does What, and Where to Hand Over**

Teams of robots with different bodies, such as a fixed bimanual arm station, a humanoid and a quadruped, increasingly share one workspace and work on several tasks at once. Coordinating them requires repeated decisions: which robot takes which task, who uses a shared resource first, and where and in what state work passes from one body to another. Existing decentralized multi-robot systems make these decisions without predicting their outcomes, while existing outcome-aware orchestration and handover methods operate within a single robot. This thesis studies decentralized heterogeneous robot teams in which each robot predicts the outcome of candidate coordination decisions, using its own body-specific experience and a world model that accounts for its teammates' current activity, before committing through a durable claim-and-lease protocol. We compare three predictors of increasing fidelity: environment rules, a lightweight learned world-action model, and a privileged simulator lookahead that serves as an upper bound. Against first-come claiming, fixed allocation, peer discussion and a faithful re-implementation of single-robot policy routing (RoboHarness), we measure team throughput, success, resource conflicts, failed handovers, prediction calibration and decision cost in a simulated coffee-service environment with an xArm-7 station, a Unitree G1 and a Unitree Go2 working concurrently. We further examine how the approach scales with team size and whether it transfers, without code changes, to a new environment (BEHAVIOR-1K household tasks) and to a new robot body joining the team. [Results: to be filled from preregistered runs; planned work is not reported as completed.]
