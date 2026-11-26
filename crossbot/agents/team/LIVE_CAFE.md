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
