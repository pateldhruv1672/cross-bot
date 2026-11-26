# xArm station team (owner: xarmTeam)

`build_team(ctx)` (core API) returns five LangGraph agents:

| Agent | Role | What it does |
|---|---|---|
| `xarm_planner` | planner (Qwen3.5-35B) | Plans ONE step per call from the handover goal, catalog skills, pack world rules, per-arm reach and shared memory; chooses skill, arm and order; replans after every result; after the goal is verified, decides follow-on handovers (e.g. `deliver_tray` for G1) through core `follow_ons` (team mode; pack emits only under the baseline flag, labelled F1). Each step carries `expect`, its own prediction. |
| `xarm_monitor` | worker (`inspect`) | Station perception: `inspect(<entity>)` is executed by the live executor's `look` (bird-eye D435i, ArUco fixtures, Cosmos-pointed SAM 3 cup + depth); records the fact changes in memory. |
| `xarm_executor` | executor (`pick`, `place`, `press`) | Runs ONE primitive through the core live bridge with the arm the safety agent approved. |
| `xarm_safety` | safety | Hard veto before motion: selected-arm reach, gripper/held object, payload, placement support/occupancy, press preconditions from the world rules (no dispense without a receptacle), claim, stop. Fails closed when geometry is unknown. Logs the prediction (catalog + rule effects + planner `expect`). |
| `xarm_audit` | audit | Catalog and world-rule effects vs fresh memory, prediction check, per-arm gripper record (changes only on verified effects), perceived positions and the executor's declared station calibration from skill results. |

Geometry sources: in live runs arm bases/reach come only from the executor's declared station calibration (`measured.station_calibration` or `measured.arm_bases`) and object positions only from perceived facts (`position`). Pack map priors are used for geometry only in the (historical) symbolic world.

Fallbacks journalled by this team: `XS1` (live) - the safety agent cannot pre-check swept-volume collisions; motion relies on the executor's collision-checked cuRobo plan (refused when none exists). All other fallbacks come from the executor results and core (`ctx.fallback`).

Live run (laptop, after the executor is ready; Isaac only, one process, claim via `laptopIsaacClaim`):
```
python -m crossbot.agents.team.core.launch --backend live --live-dir <run> --live-route xarm7_bimanual=<executor dir> \
    --teams xarm7_bimanual=crossbot.agents.team.xarm:build_team --request serve_coffee --out <run>/team
```
History (not acceptance evidence): `station.py`/`symbolic.py` and the symbolic run `xarm_team1` (2026-11-25) predate the Isaac-only rule.
