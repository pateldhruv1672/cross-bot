# Concurrent team runner: design (protocol v2, `docs/eval/PROTOCOL_coffee_concurrent.md`)

Status: design, 2026-11-24 10:40 PT. Nothing here has run. Not the v2.1 amendment: v2.1 is committed only after the
components below exist and their versions, cards and launch command are known. Section 7 lists what v2.1 must pin.

## 1. Goals and constraints

- Three robots work at the same time in one coffee_lab scene: xArm cell (two arms, one agent), G1 (tray carrier),
  Go2 (table checker). Each robot runs its own agent; they coordinate ONLY through the EventLog (`crossbot/memory/events.py`,
  #50/#58: offer, claim with lease and fencing token, accept, progress, complete with evidence) and the shared memory
  canvas. No central planner, allocator or sequencer, and no shared Python state between agents.
- Same physics, assets and gates as protocol v1: Isaac Sim 6.0.1, CPU PhysX, D00154 machine (`asset_fixes` non-empty),
  D00864 open cup, `CROSSBOT_TRAY_SUPPORT=flat_v2`, cuRobo `:18735`. Simulation only; nothing welded or teleported in
  the evaluated scene. Imagination copies (W2) are seeded from simulator truth and labelled oracle tier.
- One Isaac process per episode. Launch gate MemAvailable >= 25 GiB, abort < 12 GiB, run as its own systemd user unit
  (a terminal-scope OOM teardown killed dev_c4_b1 on 2026-11-24 07:16).

## 2. Process structure

Reuse the multitable greenlet scheduler (`tools/datagen/multitable.py`): one global physics step, cooperative
greenlets. New entry point `tools/eval/concurrent/team_run.py`, not a multitable mode, because a team episode is one
large scene rather than N small tables.

```
Isaac main loop (physics + render ticks, simulated clock = authoritative time for the episode)
 |- env greenlet      order stream: at each scheduled arrival publishes `order_arrived` and offers task brew:<k>
 |                    (producer "guest"); evaluation-only truth logger (delivery check, contacts, collisions)
 |- xarm agent        greenlet; HarnessRun stages S1-S4 per order (v1 harness = the cell's per-robot skill layer)
 |- g1 agent          greenlet; tray pickup at the station, carry route (carry_route.plan + PurePursuit), place
 |- go2 agent         greenlet; walk to a table pose, observe, report occupancy/free-space to memory
 \- imagination pool  (W2 only) K whole-scene copies on far-away grid offsets, seeded on demand
```

Each agent owns an `EventLog` client object (in-process backend shared by reference only through the store, or a
disposable Neo4j namespace per episode; never the production :7687 namespace). Agents read teammates' state only via
`EventLog.tasks()/poll()` and canvas entities, never by touching another agent's objects. Planner calls are synchronous
and block every greenlet (known from v1): the runner records planner wall time per call and the simulated time keeps
advancing only when physics steps, so throughput (simulated) is unaffected; decision wall time is reported separately.

## 3. Tasks and resources in the EventLog

Task kinds (one ledger task each; payload = crossbot.handover/v1 envelope, refs = canvas entity ids):

| task | offered by | claimable by | done when (store evidence) |
|---|---|---|---|
| brew:<k> | guest (env) | xarm (brew) | cup under outlet filled, back at handover spot (S1-S3 complete) |
| tray_load:<k> | xarm, on brew:<k> complete | xarm (cup_to_tray) | cup upright on tray (S4 rule) |
| carry:<k> | xarm, on tray_load:<k> complete | g1 (carry); | tray with cup placed on the order's table (delivery check) |
| check:<table> | g1 or xarm (or env at start) | go2 (check); g1 in P0 only | fresh observation of free space on the table |

Shared resources are leases, modelled as permanent ledger tasks `res:outlet`, `res:handover_spot`, `res:tray`,
`res:g1_dock` that a robot claims (lease 30 s, renewed by progress) and releases (store returns them to offered with a
bumped token). Fencing tokens make a stale holder's actions refused. Double claims are impossible by construction; the
metric counts them anyway (protocol: must be 0).

Freshness rule (makes the Go2 matter): carry:<k> may place only if a check of its table completed within the last 90 s
simulated and reported free space; otherwise the G1 waits at the table or requests a check.

Tray capacity: 1 cup per trip (flat_v2 tray as evaluated in v1). A second cup waits at the handover spot or on the
station table; this is the contended resource that creates wait/yield decisions.

## 4. Decision hooks (identical across conditions; only the policy behind them changes)

Every agent calls the same three hooks; the condition selects the implementation.

1. `choose_claim(robot, offered_tasks, view)` -> task or None (None = stay idle / pre-position)
2. `on_resource_busy(robot, resource, holder_task, view)` -> wait | yield (release own held leases, re-offer) | reroute
3. `choose_handover(robot, task, candidates, view)` -> candidate (handover spot offset x timing; v1 D1 offsets
   (0,0), (+15 mm,0), (-15 mm,0); and for the G1: pick up now with 1 cup vs wait for the next cup if it is <= 20 s away)

`view` = snapshot from the robot's own EventLog client + canvas: open/claimed tasks with claimant, lease and progress
notes, resource holders, own capability cards, teammates' published ETAs (progress notes carry `eta_s`).

| cond | choose_claim | on_resource_busy | choose_handover |
|---|---|---|---|
| P0 | oldest offered task within capabilities; first claim wins | wait (FIFO) | nominal |
| P1 | static role table (xarm: brew,tray_load; g1: carry; go2: check) | wait (FIFO) | nominal |
| P2 | S8 bid exchange (branch strategy S8) before claim | per S8 | nominal |
| P3 | RoboHarness routing (branch crossbot/roboharness) | per P3 | Memory Bridge handoff state |
| P4 | argmax expected throughput over candidates with predictor W* | argmax over {wait, yield, reroute} | argmax over candidates |

P4 objective per candidate a: `J(a) = p_succ(a) / (t_done(a) - now)` for the robot's own task, plus the predicted
change in teammates' completion times caused by a (only for tasks they have claimed: a delay to a claimed carry counts),
using teammates' current claims as the assumption (they keep doing what they claimed). Ties go to the P1 choice.

## 5. Predictors (RQ2)

Interface: `predict(robot, candidate, view) -> {p_success, duration_s, duration_sd, wait_s, source}`.

- W0 rules: capability cards ((s+1)/(n+2) from development history only), nominal durations per component from v1
  development logs (simulated seconds), route length / nominal speed for G1 (0.3 m/s) and Go2, queue waits from the
  current lease holders' published ETAs.
- W1 LiLa-WAM: policy_server backend (`parallelRun/wam`); predicts success and duration of the candidate from the
  current observations. NOT RUN if the backend is not ready when the condition runs.
- W2 simulator lookahead (oracle tier): K imagination copies of the WHOLE scene (all robots, objects, panel state),
  seeded from simulator truth with the v1 seeding method (pre-created RigidPrim views, check cup < 3 mm and joints
  < 0.02 rad, extended to the G1 root/joints and Go2 root/joints), one candidate per copy; teammates in a copy follow
  their current claimed task and component; rollout to the end of the contested decision's horizon or 120 s
  simulated. Cost is reported (v1 D1 cost 1012-1728 s wall per decision under GPU contention, single robot).

## 6. Risks and open items (ordered by blocking impact)

1. G1 and Go2 controllers have never run inside the Isaac 6.0.1 coffee_lab scene together with the xArm station.
   G1 tray_sim (branch g1/tray-carry 9c9e76e) runs its own small scene with the gr00t lower-body policy; its last
   gate failed on placement x (median 10.1 mm > 7 mm). Go2 uses the Isaac Lab flat-velocity surrogate (NumPy policy,
   branch go2/stock-controller c589b33). Both must be ported as components with the multitable tick contract.
2. Tray pickup at the station: the v1 chain ends with the cup on the tray on the xArm table; the G1 must pick that
   tray up from the xArm table edge (two-hand grasp, flat_v2). Reach/geometry check (CPU, cuRobo-free) first.
3. W2 cost: whole-scene copies multiply render and physics cost (G1 WBC per copy). Likely K <= 2 and bird_eye only.
4. Planner serialization: one cuRobo client per Isaac instance; the team shares one planner; xArm is the only
   planner user (G1/Go2 do not plan with cuRobo), so this is acceptable.
5. Episode length: 15 min simulated cap with planner-bound wall time (v1 ~2600 s wall per single chain) means roughly
   2-4 h wall per episode; 20 test seeds x 8 conditions is beyond the current schedule. v2.1 must state the actual
   budget (likely P0, P4, W2 first; P1-P3, W1 as available) and report others NOT RUN.

## 7. What the v2.1 amendment must pin (not yet; needs implemented components)

- Order/scene manifest (from `tools/eval/concurrent/make_orders.py`, deterministic) and its sha256.
- Component versions (commit SHAs) for xarm harness, g1 carry, go2 check, team runner; capability cards file sha256.
- Nominal durations used by W0 (from development logs, with run ids).
- Tray capacity, freshness window, lease length, imagination K and horizon, tie rules.
- Exact launch command per condition, memory gate, and the per-condition episode budget.

## 8. Build order (after WAM training finishes; no runs before the coordinator says so)

1. CPU: G1 tray-pickup reach check at the xArm table edge; port G1/Go2 tick functions (no sim).
2. Smoke: three robots spawned in one coffee_lab scene, idle 60 s, `asset_fixes` and contact logger checked.
3. Smoke: one order end to end under P0 (dev seed 70000).
4. P4/W0 hooks; dev seeds 70000-70009 for debugging; then v2.1 commit; then test seeds.

## 9. Implementation status (2026-11-24 11:20 PT)

- `tools/eval/concurrent/team_core.py`: Ledger (EventLog client per robot; resources as leased ledger tasks with
  renewal every tick), decision hooks with P0/P1/P4 policies, W0 rules predictor (cards -> (s+1)/(n+2)), agents
  (claim -> accept -> skill generator -> complete/fail -> chained offers brew -> tray_load -> carry), table-check
  freshness from stored complete events (no shared Python state between agents), order stream, metrics including
  double claims recomputed from ledger history.
- `symbolic_body.py` + `test_team_core.py`: logic unit tests only (5 pass: all orders delivered and zero double
  claims/holds under P0/P1/P4 on dev seed 70000's schedule; P1 keeps checks on the Go2; a failing skill is recorded).
  These are not results: symbolic bodies have nominal durations and always succeed.
- `bodies_isaac.py`: XArmBody maps brew/tray_load onto the v1 harness components with leases around the shared
  resources. G1Body/Go2Body raise NotImplementedError until ported. Still missing: P2/P3 adapters, W1/W2 predictors,
  the team scene builder and `team_run.py` (Isaac tick loop calling Agent.step/keepalive per robot greenlet).
- Known simplification to resolve before v2.1: a cup left on the handover spot is not modelled as holding
  `res:handover_spot` between brew and tray_load (agents release all leases at task end).
