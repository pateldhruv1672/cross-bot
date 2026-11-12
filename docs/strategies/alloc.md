# S8 task allocation: fixed vs resume-grounded discussion vs peer negotiation (E5)

Owner: strategy_alloc (integration/strategy-alloc, base main `1e24017`). Paper source: EMOS (Chen et al., ICLR 2025,
arXiv:2410.22662): robot resumes + group discussion for task assignment. Status before this work: only the
decentralized claim/lease protocol existed (`crossbot/memory/events.py`, `crossbot/runtime/robot.py`); the legacy
`TaskRunner` (centralized baseline, never the fleet runtime) and resumes (`crossbot/core/resume.py`).

## Hypothesis

How robots decide who does what changes coordination outcomes (completion, conflicts, messages/LLM calls, latency).
A frozen role table is cheapest but cannot react to load or a missing robot; deliberation over resumes can react but
costs messages, waiting and (for LLM variants) model calls and new failure modes. E5 measures these trade-offs.

## Conditions (names as in the paper diagram, plus the existing protocol as reference)

All conditions run in the SAME robot runtime (`RobotRuntime(..., allocation=..., allocation_options=...)`); only the
decision of which offered task a robot takes differs. Default (`allocation=None`) is `claim`, byte-for-byte the
previous behaviour. No condition adds a central allocator: deliberation messages are `alloc_*` notices on the shared
EventLog (`EventLog.publish`, idempotent ids, broadcast to robots with the task's required capabilities); claims,
fencing tokens and leases are the unchanged store transitions.

| Condition | Diagram name | What decides |
|---|---|---|
| `claim` | (existing) decentralized claim/lease | First capable robot claims; robots outside the kind's `prefer` role hint wait `defer_s` (5 s). Reference for every comparison. |
| `fixed` | fixed allocation (legacy TaskRunner / static assignment) | Deployment-time table kind -> robot (`static_assignment()`: capability from resumes + registry, then the pack role hint, ties by id). Producers address offers to that robot (`recipient`); nobody else may take them. The legacy `TaskRunner` itself is a centralized runner over ground truth and is not usable inside the decentralized runtime; the table is its role-hint allocation frozen at startup. |
| `discussion_det` | discussion with robot resumes | Every capable idle robot posts `alloc_argument` {resume summary, cost estimate}; robots without the capability post `alloc_abstain`. When every capable robot on the roster (from `robot_online`) has spoken, or `window_s` (5 s) after the robot first saw the task, each robot applies the same rule to the transcript: lowest estimate among speakers not holding another claim, ties by id. The winner posts `alloc_commit` and claims. |
| `discussion_llm` | same, LLM-driven | Same transcript; each robot's own LLM call names the robot that should take the task; a robot commits only if its LLM names itself. |
| `negotiation_det` | peer negotiation | Contract-net style, bilateral: the first capable idle robot posts `alloc_propose` with its estimate; a peer that is cheaper by more than `counter_margin_s` (5 s) posts `alloc_counter`; after `window_s` the proposer commits (no counters) or posts `alloc_yield` to the cheapest counter, which commits and claims. |
| `negotiation_llm` | same, LLM-driven | The peer's LLM decides whether to counter; the proposer's LLM decides keep vs yield (and to whom). |

EMOS's group discussion has a central discussion leader; Cross-Bot forbids a central allocator, so the discussion
here is leaderless: everyone reads the same transcript and decides for itself. Negotiation is our peer (contract-net)
design, not a protocol from EMOS.

Shared safety net (discussion/negotiation): a commit not followed by the committer's claim within `commit_grace_s`
(10 s) is ignored; a task still unallocated `stall_s` (45 s) after a robot first saw it falls back to `claim`
(counted as a stall). A robot with an undecided deliberation it spoke in stays available (does not start its
standing duty).

### Resume-grounded estimate (`allocation.estimate`)

Seconds this robot expects for the handover kind, from its own resume, the catalog and registry, and its memory:
sum of catalog nominal durations of the recipe skills; policy-status penalty per skill from this robot's registry
binding (same table as the legacy allocator: untrained 20 s, implemented 5 s, ...); travel = one nominal navigation
(20 s at 0.5 m/s) scaled by the resume's nav speed per change of spatial target (0 for fixed bases; 0 for a survey of
the region the robot is already `located_in`); minus the pack role-hint bonus (60 s, legacy `PREFER_BONUS_S`); plus
load (0 for idle robots). Target poses are not in deployment memory, so travel is not metric. Arguments also carry
the resume summary (embodiment, mobility, nav speed, arms/hands, payload, perception range, sensor kinds, skills).

## Metrics (E5)

Per run: completion (all ledger tasks; operator-requested tasks; serve chain delivered), latency (offer -> complete,
offer -> first claim, makespan; virtual seconds), conflicts (double active claims from history replay, refused
claims, contradictory commits = >1 committer per task version, commit not honoured = a different robot claimed after
a commit, tasks actuated by >1 robot, stall fallbacks, ignored commits), messages (`alloc_*` notices by kind, all
events) and LLM use (calls, errors, invalid answers, wall seconds, tokens).

## Evidence class: symbolic

`crossbot/experiments/alloc_e5.py`: privileged `SymbolicWorld` bodies (coffee_lab pack) through the real runtime,
one thread per robot, shared in-memory `EventLog` (same state machine as the Neo4j backend; leases need a virtual
clock, Neo4j uses DB time) and `SharedCanvas`, discrete-event virtual time (one participant runs at a time, earliest
wake-up first, FIFO ties; deterministic). Durations are the symbolic world's. Limitations: world effects apply at
dispatch, the robot then waits its duration; there is no true concurrency, so store-level races (simultaneous
claims, simultaneous commits) cannot occur in this harness; LLM wall time is reported but adds no virtual time.
Survey sightings are reported for every waypoint visited (world visibility with the robot's resume perception range).
Nothing is physical; no Isaac, no hardware.

Workloads: `nominal` (1 serve_coffee -> deliver_tray, 1-3 locate_person in 90 s), `burst` (1 serve + 4 locate in
15 s), `dropout` (nominal + 2 late locates; go2 goes offline at 30 s and stays on the roster). Fleets: F3 = go2, g1,
xArm; F4 = F3 + h1 (resume-only humanoid without hands; survey-capable). go2's standing survey duty runs throughout.
