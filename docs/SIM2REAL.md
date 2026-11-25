# Sim2real: the bridge contract is the seam

`cogport/adapters.py`'s `RemoteIsaacRobot` is a plain HTTP/JSON client. It
does not import `pxr`, `omni`, or any Isaac Sim module -- it only assumes a
process somewhere answers these four routes the same way:

```
GET  /status                          -> {"scene_ready": bool, "warnings": [...], "<robot>": {"joints": [...], "dofs": N}, ...}
GET  /observe?robot=<name>            -> {"robot", "joint_names", "joint_positions", "images_png_base64", ...}
POST /command {"robot","targets":{}}  -> {"ok": bool, "applied_joint_names"?: [...], "error"?: str}
POST /reset                           -> {"ok": bool}
```

Because the cognitive core (LangGraph planner, memory, benchmark) only talks
to this adapter, swapping sim for real hardware is a `--sim-url` change, not
a code change -- *provided* a real implementation of the contract exists for
that embodiment.

## Implementations

| Embodiment | File | Status |
| --- | --- | --- |
| xarm_left / xarm_right / g1_revo2 / go2 (sim) | `isaacsim/run_scene.py` | Verified: real Isaac Sim physics, joint control, camera frames. |
| xArm7 (real hardware) | `workers/real_xarm_bridge.py` | Written, compiles, SDK imports cleanly. **Not yet run against a physical arm** -- connect one and verify `/status` reports `joint1..joint7, drive_joint` before trusting it for anything beyond a dry run. |

## The non-negotiable safety invariant

Both bridges load the **same** `configs/sim_joint_map.json` and enforce the
**same** two checks before moving anything:

1. `allowed_joint_names` -- a joint not explicitly approved is rejected, sim
   or real, identically.
2. `max_delta_rad` -- a commanded delta larger than this, measured against
   the bridge's own freshly-read current position, is rejected.

This is why `configs/sim_joint_map.json` is version-controlled and reviewed
once, not duplicated per-bridge: the same file gates both, so a joint map
approved for sim carries its exact meaning over to real hardware. Approving
a wider or looser map "for the real robot" because sim was more permissive
would defeat the entire point of this seam -- don't do that.

## What does NOT carry over automatically

- **Ground-truth object poses and grasp verification.** The simulated bridge
  fabricates `red_ball`/`cyan_bowl` world positions because it has direct
  access to the physics state. Real hardware has no such thing -- there is no
  "`verified`" field in `real_xarm_bridge.py`'s `/observe` output. Wiring in
  a real perception system (camera + detector) is a separate, explicit task;
  until then, `pick_object`/`place_object` skills can execute real motion but
  will correctly time out as `SKILL_TIMEOUT_UNVERIFIED`, never a fabricated
  success.
- **Camera-to-model mapping.** A VLA's camera_key_map (e.g.
  `configs/pi05_input_map.candidate.json`) was derived against sim camera
  names (`overhead`, `xarm_left_wrist`). A real deployment needs its own
  mapping from whatever real cameras are mounted to the same model input
  keys -- same verification discipline, different source data.
- **Units and calibration that happen to be numerically close in sim.** The
  real xArm gripper SDK reports position in raw encoder-like units (~0-850);
  sim's `drive_joint` is in radians (~0-0.85). `real_xarm_bridge.py` divides
  by 1000 to align them -- a reasonable, documented conversion, but still
  worth confirming against the physical gripper's actual open/close
  positions before trusting any VLA's gripper calibration end to end.

## Extending to another embodiment

To add a real-hardware bridge for G1 or Go2: implement the same four routes
against that robot's SDK, load `configs/sim_joint_map.json` the same way,
and keep `/observe`'s `images_png_base64`/perception fields honest about
what the hardware can actually report. Don't copy sim's fabricated
`objects`/`verified` fields into a real bridge.
