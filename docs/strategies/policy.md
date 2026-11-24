# Strategies S3, S4, S5 (policy inputs): design note

Owner: `strategy_policy` workstream, branch `integration/strategy-policy`. Base: `dataset/lerobot-export` @ `ba7e9f2`
(the LeRobot exporter, press QA and smoke tooling this work extends, PR #64, unmerged) merged with `main` @ `1e24017`
as `bf259d3` (no conflicts). The dataset branch is the real code path for export/loader; that is why it is the base.

Paper diagram (`docs/diagrams/paper_strategies.mmd`, branch `docs/paper-strategies-status`):

| ID | Paper | Strategy as named | Experiment |
|---|---|---|---|
| S3 | SeeR-VLA | EEF-origin pointmap encoder vs RGB-only pi0.5 | E1 depth for the policy: closed-loop task success |
| S4 | ZETA | gripper-frame state/actions vs joint space | E1 |
| S5 | Cloak | mask on vs off; zero-shot vs fine-tuned on flat-mount demos | E2 flat-mount transfer: task success |

## Hypotheses

- **S3/H1** Giving the policy metric geometry anchored at the end effector (pointmap in the acting arm's TCP frame)
  raises closed-loop success over RGB only, and over depth encoded as an image (`depth3-v1`, the #70 alternative).
- **S4/H2** Gripper-frame state and actions (pose deltas in the current TCP frame) generalise better across machine
  layouts/arm sides than absolute joint targets.
- **S5/H3** Masking the gripper in the wrist image lets a DROID-trained pi0.5 (Cloak) act on the xArm zero-shot; with
  the flat UFactory stand the gripper is nearly invisible, so masking should matter little there, and fine-tuning on
  flat-mount demonstrations should matter more.

## Conditions (each is a selectable configuration of the real exporter)

`crossbot.datasets.policy_inputs.PolicyInputs`, passed to `lerobot_export.export(..., policy_inputs=...)`. `None` or
the default config leaves the export byte-for-byte unchanged (tested). CLI: `tools/strategies/export_policy_condition.py`.

| Condition | Strategy | Export | Policy inputs | Action |
|---|---|---|---|---|
| `rgb_joint` (A0) | baseline | variant `rgb` | 3 RGB + joint state (16) | joint targets + gripper (16) |
| `rgb_depth3` (B1) | S3 alt. | variant `rgbd_input` | + `<cam>_depth3` per camera | joint (16) |
| `rgb_pointmap` (B2) | S3 | `pointmap=True` | + `<cam>_pointmap` per camera | joint (16) |
| `rgb_gripperframe` (G) | S4 | `state_action="gripper_frame"` | 3 RGB + TCP pose state (20) | per arm TCP delta + gripper (14) |
| `rgb_mask` (M) | S5 | `mask="cloak"` | 3 RGB, wrist gripper pixels masked | joint (16) |

### S3 pointmap (`pointmap-eef-sqrt8-v1`)
Colour-aligned depth (uint16 mm, lossless in the recording) is back-projected with `K_color` into the colour optical
frame, transformed with the recorded `T_world_cam` and the acting arm's recorded TCP pose into the TCP frame. Same
validity range as `depth3-v1` (0.15-2.5 m) so B1 and B2 see the same pixels. For image encoders it is stored as a
uint8 3-channel image with a fixed signed square-root companding (R = 1.5 m; about 4.3 mm resolution at 5 cm, 1.9 mm at
1 cm, 12 mm at 1.5 m; invalid = (0,0,0)). The exact float pointmap is available at load time from an `rgbd` export
(`eef_pointmap_from_item`). "Encoder": with SmolVLA/pi0.5 the pointmap goes through the policy's own image encoder; a
dedicated SeeR point encoder is not implemented (no official release found in the repo; not available here).

### S4 gripper frame
FK of the cuRobo URDF (`configs/curobo/xarm7_gripper.urdf`, link_base -> link_tcp, the planner's model). State per arm:
TCP position + 6-D rotation in the arm base frame + measured gripper. Action per arm: `T_tcp(q_meas)^-1 T_tcp(q_cmd)`
as translation + rotation vector in the current TCP frame + commanded gripper. Base-independent; the pose inverse
(`compose_delta`) is exact; joint targets for execution need IK (`ik_dls`, seeded at the measured joints), which is
approximate and is measured (M3). Joint state/action are kept under `aux.joint_state` / `aux.joint_action` (never a
second ACTION key).

### S5 masks
Masks come from Cloak's own renderer (`XArm7MaskRenderer`, MuJoCo, patched embodiment in `integrations/cloak`) with
Cloak's nominal UFactory Camera Stand 2 extrinsics, rendered at the recorded 848x480 with fy from `K_color`
(`tools/strategies/render_gripper_masks.py`, runs in the Cloak env, per-episode bit-packed sidecar). The exporter
dilates them like Cloak inference (`k=16` over the union) and paints the wrist pixels black. Cloak itself masks patch
tokens inside pi0.5 (`pixel_mask`); painting is the equivalent for policies without a patch-mask input (SmolVLA). The
raw sidecar masks can feed Cloak's patch masking directly.

## What is symbolic, simulated or physical
Everything here is **simulation**: Isaac Sim 6 press_button recordings (scripted cuRobo expert, privileged targets,
`excluded_from_training`, diagnostic). No hardware. Masks are rendered from a MuJoCo model of the gripper, not from the
Isaac render. Policies: none trained (training not authorised); only smoke forward/backward passes.

## E2 flat-mount demonstrations: what exists and what is needed
Measured (M6): the simulated wrist cameras sit on the nominal UFactory Camera Stand 2 (Cloak's
`XARM7_CAM_TO_GRIPPER_LEFT/RIGHT`), so the 86 press QA candidates **are simulated flat-mount demonstrations**. They are
not sufficient for E2 as defined:

1. **Embodiment/format.** Cloak fine-tuning expects DROID-format single-arm data: one wrist image (320x180 after
   resize) + one or two exterior images, 7 joint positions + gripper in [0,1] (0 = open), actions in the DROID action
   space of the Cloak checkpoint (joint velocity or position chunks, `(T, 8)`), and the language instruction. Ours are
   bimanual, three 848x480 cameras, joint-position targets at 15 Hz. Needed: a per-arm DROID-format view (acting arm's
   wrist cam + bird_eye as exterior, idle arm dropped), retargeted through Cloak's `XArm7IKTransform` inverse (xArm
   fingertip poses -> Franka/Robotiq joint targets) because Cloak's policy acts in Franka space.
2. **Task coverage.** Press-button only, 16 machine layouts, 6 buttons; E2 needs the tasks evaluated (at least
   press_button and pick_cup / place_under_outlet) with >= 50 accepted demos per task per arm on the flat stand
   (Cloak fine-tuning runs used tens to hundreds of episodes per task; a pilot size, to be pre-registered).
3. **Release.** Recorder flag `excluded_from_training`, human contact-sheet review (82/86 not reviewed), per-step
   contact log, camera baseline v0 fix (RGB/depth offset sign) and licence/storage decisions (#70) must clear first.
4. **Real flat-mount demonstrations** (teleoperated, physical UFactory stand) are needed for any real-robot E2 claim;
   none exist and none are authorised.
5. **Evaluation**: Cloak-VLA weights are on the Spark but zipped/unverified (`~/Dhruv/checkpoints/cloak_vla`); the
   openpi websocket server and the closed-loop Isaac client (`sim_node.py --mode policy`) are written but not run.
