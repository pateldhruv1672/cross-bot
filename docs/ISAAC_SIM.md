# Isaac Sim 6.2 integration

> **Status update (verified on this machine):** the scene bridge boots real
> Isaac Sim 6.0.1 physics for all four robots, including the real G1+Revo2
> USD from `vendor/g1_isaac_description` (not the stock-hands placeholder),
> and all six configured cameras (`overhead`, `xarm_left_wrist`,
> `xarm_right_wrist`, `g1_head_left`, `g1_left_hand`, `g1_right_hand`) produce
> real rendered PNG frames via `/observe`. Three real bugs were found and
> fixed along the way: a duplicate-xformOp crash on referenced assets, an
> assumption of exactly one PhysX articulation root per robot (xArm7's real
> asset has two: arm + gripper), and `world.step(render=not args.headless)`
> silently disabling ALL camera rendering in the documented `--headless` run
> mode. See `README.md`'s "Run it" sections for exact commands. The G1
> Revo2 **joint map remains unapproved** -- loading and rendering the asset
> is not the same as approving it for control; see the gating note below.

## Installation and launch

Download and install Isaac Sim 6.2 on an NVIDIA GPU host. Use the simulator's
bundled Python. Legacy `isaacsim.core.api` wrappers remain present in 6.2,
but are deprecated in favor of `isaacsim.core.experimental` APIs; this sample
is meant to be migrated after your workstation's API/version is confirmed.

```bash
cd cognitive-portability-isaacsim
~/isaacsim/python.sh isaacsim/run_scene.py --headless
# In another shell:
curl -s http://127.0.0.1:8765/status
curl -s 'http://127.0.0.1:8765/observe?robot=xarm_left'
```

**The scene uses NVIDIA's official robot USD assets**, not assets assumed to
exist in SimReady Central. `xarm_left`, `xarm_right`, `g1_revo2`, and `go2` are
loaded at separate positions. The stock G1 does not represent a verified
BrainCo Revo2 configuration. Supply a custom hand-attached USD via `--g1-usd`
and inspect all 26 controlled channels. Go2 has no locomotion policy in this ZIP.

The scene uses simple Isaac primitives for baseline test props and can load
*locally downloaded* SimReady prop USD files with `--simready path/to/resolved.json`.
Follow `docs/SIMREADY.md` to pin and license them. USDs and HF checkpoint weights
are intentionally not redistributed in the ZIP.

## Camera and VLA integration

`/observe` reports joint names, joint positions, object ground-truth XYZ,
PNG base64 frames from **any successfully initialized camera**, and simple
pose-based success signals. It does **not** falsely label an overhead camera
as a wrist or G1 head camera. The selected xArm Pi0.5 policy expects three
image keys plus 32D state; the data/card descriptions require reconciliation.
The G1 GR00T policy expects a head camera and exact 14 arm + 12 hand values.

Before using a VLA, mount, calibrate and name robot-specific cameras; then
implement a validated observation transform matching the model preprocessor.
The generic `/predict` workers ship as offline inference validation tools,
not as automatically mapped controllers.

## Joint control safety

All action commands are blocked until `configs/sim_joint_map.json` contains
explicitly verified joint names copied from `/status`. Each command is checked
against a configured per-frame maximum delta (rad). You must also verify
joint limits, mimic gripper joints, arm handedness, collision geometry and
other controls before disabling this block. Never replay the G1 BrainCo 26D
policy on the stock G1 USD: the hand joints do not match.

The pose-based verifier is suitable for initial logging only; research-grade
grasp success requires contact, object pose, and grasp-state validation.

## End-to-end benchmark (fail-closed)

```bash
cogport benchmark --backend isaac --embodiments xarm_left xarm_right \
  --policy-url http://127.0.0.1:8770 --trials 3 --output results/isaac_trials
```

This command will report a **failed/blocked trial** unless the VLA gateway
returns validated named joint commands and the Isaac scene verifies outcomes.
It cannot silently substitute the mock robot or declare success.

## Updated G1+Revo2 asset and actual camera mounts

Use the tested-source USD **asset description** from
https://github.com/isri-aist/g1_isaac_description (`usd/g1_revo2.usd`) rather
than the stock G1 USD. This is a published assembled G1 29-DOF with both Revo2
hands and PhysX mimic joints; no USD files are included in this ZIP.

`/status` reports articulation root paths and DOF lists.
`/prims?robot=g1_revo2` reports likely wrist/head/hand/torso prim paths. Add
correct mount paths to `configs/camera_mounts.example.json`, then supply the
resolved file as `--camera-mounts`. This creates a camera *under that link*,
instead of inaccurately using an overhead view as a G1 head camera.

```bash
~/isaacsim/python.sh isaacsim/run_scene.py --headless \
    --g1-usd "$PWD/vendor/g1_isaac_description/usd/g1_revo2.usd" \
    --camera-mounts configs/camera_mounts.validated.json
curl -fsS 'http://127.0.0.1:8765/prims?robot=g1_revo2'
python tools/propose_g1_maps.py --status /tmp/cogport_status.json
python tools/preflight.py --robots g1_revo2 g1_unifolm \
   --endpoints configs/policy_endpoints.local.json
```

This path still needs a **standing/balance controller and proper contact-based
manipulation verifier**. The stock spherical object/pose tolerance is an initial
proxy and should NOT be reported as research-grade grasp success.
