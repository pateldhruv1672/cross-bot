# xArm station policy

The station policy evaluates a proposed primitive against the selected arm, fresh station facts, gripper state, task lease, stop state, and the adapter's clearance verdict. The prompt uses goal atoms, available skills, world rules, observed facts and per-arm reach. A separate observation audit checks the resulting facts against expectations rather than equating executor success with task success.

`SymbolicStation` uses full, privileged `SymbolicWorld` observations and separate local gripper occupancy. Its clearance verdict does **not** represent collision checking. On ambiguous pick/place outcomes, the caller must stop dispatch until reconciliation rather than treat the occupancy cache as authoritative. The model prompt is not a motion authorization path.

Focused coffee-lab reproduction: pick a mug with the left arm; veto pressing with a full gripper and no positioned cup; veto left-arm tray placement (0.939 m versus 0.700 m); place onto the machine and press with an empty gripper; independently verify `contents` in a fresh snapshot. Removing the contents observation causes the audit to fail even when executor success is true. The reproduction is not a proof of goal-only planning, handover, or Isaac motion.

Live integration requires a separate contract: the draft `pick` only validates reach and the following `place` performs the whole physical move. A successful check must not write `held_by`. Use a distinct preparation state with observed source pose, chosen arm and matching subsequent operation, or wait for a separately observed physical grasp. Explicit trajectory clearance and fresh measured effects remain mandatory.


## LangGraph team (core API v1)

`build_team(ctx)` returns five agents: `xarm_planner` (Qwen3.5-35B; goal-only planning, replans after every result), `xarm_monitor` (fan-out observation plus fact-level change detection), `xarm_executor` (one primitive with the approved arm), `xarm_safety` (base rules plus the station rule above; it may only fill a missing arm when exactly one arm passes) and `xarm_audit` (catalog and world-rule effects against fresh memory; per-arm gripper record only on verified effects).

Fallbacks: pack `emits` are off in team mode (F1). If the goal holds and nothing was offered, the planner gets one generic question about follow-on work (no kind named) and offers the handover itself. `CROSSBOT_TEAM_PACK_EMITS=1` restores the core behaviour as a labelled baseline. Until the symbolic world honours `params.arm`, every symbolic execution journals F3 (world checks the nearest arm; the safety agent checked the selected arm first).

Run: `env -u PYTHONPATH ~/Dhruv/xarm_bimanual/.venv_crossbot/bin/python -m crossbot.agents.team.core.launch --out <dir> --teams xarm7_bimanual=crossbot.agents.team.xarm:build_team`.
