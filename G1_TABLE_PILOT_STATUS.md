# G1 coffee-table pilot: blocked, no dataset release

Scope approved: 20 pickup/lift/hold episodes and 20 placement episodes, random 1-4 cups and fill levels, independently varied reachable tray yaw. G1 opposite xArm bases; retain same table, both xArms, machine. Support runners approved by Dhruv.

## What was implemented
Isolated Spark worktree ~/Dhruv/wt/g1-table-pilot40, branch integration/g1-table-pilot40, base9c9e76e. .autopush-skip present. No commit/push/merge. New table_pilot.py + tray_table_sim.py and geometric grasp config. Reuses coffee-flow@1e7f80b station builders/assets; setup SHA256994cb032e4c216143d704c6fa982424f683f4da0920bc1abb2046f90607bbdcb. Table1.83x0.91m, solid40mm top at0.9m (simulation placeholders, not measured hardware). Two 60mm-high,250x25mm runners with 130mm transverse separation, all collisions retained. Mesh mug visuals, rigid cylinder collision/payload, visible coffee surfaces, mass/CoM/freeboard per fill, no fluid simulation. RGB-D head camera + full arm/hand/body state/commands recorded from settle.

## Outcome: NOT ready
11 bounded DEVELOPMENT diagnostics, same development seed1000, no held-out evaluation. **0 accepted pickup episodes; 0 placement episodes.** No 40-episode batch, no export, no Hugging Face upload, no training/hardware/full suites or subagents.
- v1: startup initializer wrongly assumed one xArm articulation; official model has arm AND gripper roots. Fixed.
- v2: nonfinite G1 transforms at first physics step, 0frames.
- v3/v4: scene spawn guard refused, 30frames each.
- v5: initial artificial pregrasp IK refused.
- v6: stable tray0.960m and0.00deg tilt across2s; RGB-D236frames. Approach did not attain a reachable tray pose. Pre-lift contact/geometry check refused, no lift. Source screenshot pilot-v6-approach.jpg is a scene/approach, NOT a successful pickup.
- v7: rigid WORLD-frame yaw-90deg change retains same station-relative poses; PRE-MOTION reach check added, stopped at unreachable plan160frames. NB original in_path_err_mm is millimetres; fixed the new check's first unit mismatch before later runs.
- v8: explicit TGS in composed scene gave nonfinite first-tick state,0frames. PGS gives finite states, not necessarily valid task physics; label solver change, don't assume it matches old default.
- v9/v10: stationary-start boundary (no walking) and shifted supported tray toward front edge; tray disturbed during initialization, spawn refusal30frames each, G1 fell. No gate relaxation.
- v11: warm-started G1 away from table then reset G1 root to initial pose BEFORE recording, after setting joint coordinates. Tray/cups never moved/attached. Still failed: at first logged tick tray displaced32.2mm, z-3.7mm, tilt6.6deg; cup shifted30.2mm and tilted11.3deg. Later tipped/fell; G1 fall0.28s. Spawn gate refused.30frames. Latest screenshot is actual failure.

## Verified source-level cause to investigate next
Installed SimulationManager.initialize_physics() runs a physics step BEFORE it creates tensor views (read actual installed source). Thus actor poses must be contact-safe at load, not only after tensor q initialization. Latest actual G1/table or self-intersection cause remains UNVERIFIED: do NOT claim proven specific contact without a per-link contact/penetration probe.
Next: inspect STATIC composed USD/body bounds and INITIAL hand/torso/leg collision pairs at the requested standing pose before any new solver rollout. Compare authored G1 body/link transforms vs URDF FK at zero/standing joints and root-reset semantics. Fix initial scene composition, then one pilot only. Do not scale failures. Preserve all old gates; new geometric grasp guard was distinct from old empirical stand envelope. Current grasp yaw55deg/wrist_back40mm, base standoff340mm. Table source scene rigid-rotated-90deg in world, relative layout retained. Current pilot script uses PGS+CCDoff. No success-rate claim.

## Recording limitations before dataset release
--episode baseline records ONE robot only: one recorded attempt per process for this pilot. Do not launch20seeds and claim20recordings. Need valid pickup first, then valid placement (placement currently unrun). Recheck metadata/time/state/action/depth/contact coverage, split/asset licences/LeRobot loader and human frames before public release. Place-only clips require physically acquired held state; no scripted grasp attachment or mid-record object reset.

## Runtime evidence
All raw attempts and logs: ~/Dhruv/data/g1_table_pilot40/. Current code uncommitted at worktree above. Current user-account Firebase state is cross-bot/state/workstreams/g1/trayPickupCollectionRequest. Old other-account coordinator may be active; do not kill its kin_pose_search job. Simulator slot released after actual process exit.
