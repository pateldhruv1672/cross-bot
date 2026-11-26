# Integrated live café run: design and readiness (core owns the launcher)

Direction (Dhruv, 2026-11-25 ~22:15 PT): Isaac Sim only for new execution and validation. No symbolic pre-merge or
integration runs (earlier symbolic runs in `~/Dhruv/sim-eval/agent_teams/` are labelled history, not acceptance evidence).
Milestone: ONE shared café scene, all three teams driving Isaac physics from goals and shared memory, visible on the laptop,
one Isaac process, every action outcome and every fallback reported, multiple cameras recorded at 1x simulation speed.

## Shape
```
laptop (RTX 5080, visible)                                            Spark (services over Tailscale 100.104.2.79)
  Isaac host: ONE process, envs/coffee_lab/usd/coffee_lab.usda          Qwen3.5-35B :8002 (planners)
    xArm station controller  <- <run>/station/cmd,res                   Cosmos-Reason2-8B :8001, SAM 3 (tunnel)
    G1 tray controller       <- <run>/g1/cmd,res                        Neo4j shared memory (ONE db + ONE namespace)
    Go2 customer controller  <- <run>/go2_customer/cmd,res
    cameras: wide café, station, tables, robot heads; 1x mp4
  team launcher: python -m crossbot.agents.team.core.launch --backend live --live-dir <run>
    --live-route xarm7_bimanual=station g1=g1 go2=go2_customer --teams <three build_team factories>
```
* The host steps PhysX continuously and polls the three executor dirs (existing file protocol,
  Firebase `parallelRun/e2eLive/protocol`). Each robot runs ONE command at a time; the three robots run concurrently.
* The team launcher runs on the laptop so cmd/res files are local; planners/vision/memory are reached over Tailscale.
* `CoreLiveWorldServer` (core) forwards the planner's `arm` in every cmd (the bridge file is not edited).

## In-process skill controller contract (requested from each executor owner)
```python
class Controller:
    robot: str; skills: tuple
    def setup(self, stage, world, lab_frame) -> None      # build/attach the robot + props in the café stage (session layer)
    def start(self, cmd: dict) -> dict | None              # accept one cmd {seq, robot, skill, params, arm?}; dict = immediate result
    def step(self, sim_t: float, dt: float) -> dict | None # NON-BLOCKING: advance one physics tick; result dict when done
    def cameras(self) -> list[str]                         # prim paths to record at 1x
    def stop(self) -> None
```
Result dict = the protocol's res (success, failure_reason, facts with source, measured truth_* for scoring, evidence,
sim_t0/sim_t1) plus `fallbacks: [{id, where, why}]` for every non-agent decision inside the skill.

## Readiness blockers (recorded 2026-11-25 22:20 PT, before taking the laptop slot)
| id | blocker | owner | state |
|---|---|---|---|
| B1 | No shared café host: each executor is its own Isaac process with its own scene (xArm primitives: training scene 788; G1: tray-counter scene; Go2: coffee_lab.usda with xArm/G1 static) | core | host to build (cafe_host) |
| B2 | Skills are not in-process step controllers: xArm primitives run inside tools/datagen/collect.py stages; G1 `Executor` lives inside tray_sim.py; Go2 has task.step(t) (closest) | xarmPrimitives, g1Executor, go2Team | requests filed |
| B3 | G1 skills only in its tray-counter scene: straight ~0.47 m walk, 0.784 m counter not the 0.759 m café desk, one delivery per run, no café route | g1Executor + g1Team (F10) | request filed |
| B4 | xArm primitives proven only on training scene 788 assets; café station (xarm_station.usda) frame/assets/aliases not confirmed; proof run pending | xarmPrimitives | request filed |
| B5 | Live cmd carries params only; the planner's arm was dropped | core | fixed in core: CoreLiveWorldServer forwards arm (needs controllers to honour it, xArm team request already filed) |
| B6 | Memory split: xArm primitives write a disposable Neo4j (bolt 7731 tunnel, own namespace); teams use the launcher's Neo4j namespace | core + xarmPrimitives | run must set CROSSBOT_MEMORY_ENV/NS to the launcher's db+ns |
| B7 | Laptop Python env for the team processes (langgraph 1.2, neo4j, repo at agents/langgraph-teams) not verified | core | to check (read-only) |
| B8 | Laptop slot: held by Go2 go2c_lap7 (claim expires ~23:16 PT); Spark too little free memory for Isaac with Qwen+Cosmos+SAM 3 | coordinator | wait; claim via read/write/re-read and verify kit.exe exited |
| B9 | Team branches: only agents/g1-team exports build_team (88331d9); xarm-team, go2-team not yet; nothing merged; symbolic pre-merge not allowed | team owners + core | merge on import/construct check, prove in Isaac |


## Shared café host (core, prepared 2026-11-26; NOT run in Isaac yet)
Files on the local prep branch `core/cafe-host` (based on agents/team-core 48f21a4, not pushed):
* `crossbot/agents/team/core/cafe_host.py`: Kit shell. One visible SimulationApp, `coffee_lab.usda`, all edits on the session layer, PhysX at
  `--physics-hz` (200), a physics-step hook `host.on_physics(cb)` for torque-level control, controllers' `step()` at the app rate,
  fixed café cameras (entrance, seating, overview) plus every controller's `cameras()`, frames on the SIM clock, `<cam>_1x.mp4` + `mosaic_1x.mp4`.
* `crossbot/agents/team/core/cafe_host_core.py`: pure Python, CPU-checked. Executor slots speak the existing file protocol unchanged
  (`<run>/<executor>/{ready.json, cmd/, res/}`), so `launch.py --backend live --live-route ...` and `CoreLiveWorldServer` are unchanged.
  One command at a time per robot, all robots stepped in one loop; exceptions become failed results with fallback `HOST-EXC`;
  a stop while busy gives `HOST-STOP`. Physical identity: `entities()` {pack id: prim path} from every controller, one prim per id or the
  host refuses to start (`identity.json`). The host never issues commands and never writes shared memory.
* `crossbot/agents/team/core/cafe_bindings.py`: `g1` binding = `G1CafeController` (g1/cafe-controller 338a831) on a real `G1Body`; refuses
  without one (no stand-in).
* `crossbot/agents/team/core/cafe_record.py`: sim-clock JPEG recorder and 1x encoder (same scheme as the Go2 executor).
* `tools/e2e/cafe_evidence.py`: post-run evidence (memory consumption across robots, EventLog chain, identity, measured verification,
  1x video durations, all fallbacks, not-scripted) -> `<run>/evidence.json`.

### Binding interface each owner provides (`--bind robot=executor=module:factory[?json]`)
`factory(host, **kwargs) -> controller` with the LIVE_CAFE contract above plus:
* `ready() -> dict`: skills, accepts, state, robot_pose_lab, pose_source, entity_aliases (written to ready.json by the host).
* `entities() -> {pack id: prim path}`: the physical objects it manipulates or observes (tray, mug_1, coffee_machine, tables ...).
* optional `factory.preflight(**kwargs) -> str|None`: Kit-free readiness reason.
`host` gives `app`, `stage`, `lab_frame` (coffee_lab), `physics_hz`, `sim_t`, `on_physics(cb)`, `run_dir`.
Scenario (customer arrival, Go2-owned, host side): `factory(host)` -> `setup(stage, world, lab_frame, emit)`, `step(sim_t, dt)`, `stop()`;
`emit(kind, **kw)` writes scoring truth to `scenario.jsonl` only.

### Readiness checklist (machine-checked by `cafe_host --preflight-only`; the host refuses to start otherwise)
| item | owner | state 2026-11-26 03:5x PT |
|---|---|---|
| built coffee_lab.usda on the laptop | core | path to confirm on the laptop |
| xArm in-process station controller on xarm_station.usda (B2/B4), `arm` honoured, launcher's Neo4j ns, entities() | xarmPrimitives | missing |
| G1Body binding for G1CafeController (G1-B1), entities(); café pick/place/carry (G1-B2..B5) | g1Executor | controller 338a831 exists, body missing |
| Go2 in-process controller split from go2_customer_executor.py + host-side customer scenario, entities() | go2Team | missing |
| one shared lab frame / prim paths for tray, mug_1 across robots | all three | checked by host at setup |
| planner backend for three planners (Qwen on the Spark is stopped) | coordinator / Dhruv | undecided (OpenRouter being prepared; paid calls need approval) |
| layout priors: `pack` (static fixtures/map, labelled layout) or `none` | Dhruv | recommend pack; no people facts either way |
| ffmpeg, Neo4j env, laptop venv with langgraph | core | ffmpeg in sandbox OK; laptop to check at launch |
| exclusive laptop claim (read/write/re-read) and kit.exe exited | launching chat | at launch |

### Single-run launch path (after every row above passes)
1. Claim `cross-bot/state/parallelRun/laptopIsaacClaim` (read, write, re-read), verify no `kit.exe`.
2. Worktree = agents/team-core (with cafe host) + overlays: agents/xarm-team, agents/g1-team, agents/go2-team, g1/cafe-controller, the
   station and Go2 controller branches; record every overlay commit in `run_spec.json`.
3. Host (visible): `isaac python -m crossbot.agents.team.core.cafe_host --run-dir <run>\live --usd <coffee_lab.usda>
   --bind xarm7_bimanual=station=<station factory> --bind g1=g1=crossbot.agents.team.core.cafe_bindings:g1?{"body":"<G1Body>"}
   --bind go2=go2_customer=<go2 factory> --scenario <customer arrival factory> --run-spec <run>\run_spec.json`
4. Teams: `python -m crossbot.agents.team.core.launch --backend live --live-dir <run>\live
   --live-route xarm7_bimanual=station g1=g1 go2=go2_customer --teams xarm7_bimanual=crossbot.agents.team.xarm:build_team
   g1=crossbot.agents.team.g1:build_team go2=crossbot.agents.team.go2:build_team --request none --done-task deliver_tray
   --ns test:agent_teams:cafe_<stamp> --keep-ns --timeout 0 --out <run>\team` (no --scenario, no --events).
   Go2's duty notices the arriving customer and offers serve_coffee; xArm's planner offers deliver_tray after its goal holds; G1 reads
   Go2's sitting_at from shared memory. No step order exists anywhere in code.
5. STOP file -> host finishes running commands as HOST-STOP, writes host_report.json and 1x videos; then
   `python tools/e2e/cafe_evidence.py --run <run>\live --team <run>\team`; release the claim.
