# xArm station policy

The station policy evaluates a proposed primitive against the selected arm, fresh station facts, gripper state, task lease, stop state, and the adapter's clearance verdict. The prompt uses goal atoms, available skills, world rules, observed facts and per-arm reach. A separate observation audit checks the resulting facts against expectations rather than equating executor success with task success.

`SymbolicStation` uses full, privileged `SymbolicWorld` observations and separate local gripper occupancy. Its clearance verdict does **not** represent collision checking. On ambiguous pick/place outcomes, the caller must stop dispatch until reconciliation rather than treat the occupancy cache as authoritative. The model prompt is not a motion authorization path.

Focused coffee-lab reproduction: pick a mug with the left arm; veto pressing with a full gripper and no positioned cup; veto left-arm tray placement (0.939 m versus 0.700 m); place onto the machine and press with an empty gripper; independently verify `contents` in a fresh snapshot. Removing the contents observation causes the audit to fail even when executor success is true. The reproduction is not a proof of goal-only planning, handover, or Isaac motion.

Live integration requires a separate contract: the draft `pick` only validates reach and the following `place` performs the whole physical move. A successful check must not write `held_by`. Use a distinct preparation state with observed source pose, chosen arm and matching subsequent operation, or wait for a separately observed physical grasp. Explicit trajectory clearance and fresh measured effects remain mandatory.
