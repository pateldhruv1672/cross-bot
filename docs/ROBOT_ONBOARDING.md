# Onboarding a robot with a resume

A robot joins by adding one file, `configs/robots/resumes/<id>.yaml` (schema `crossbot.robot_resume/v1`), plus a
deployment entry (where it starts) in the env pack, or nothing if the pack's `default_spawn` is fine. No code changes.

## Sections

| Section | Required | Used for |
|---|---|---|
| `identity` (`id` = file name, `description`, maker, model) | yes | prompts, AgentCanvas bridge name |
| `embodiment_class` (quadruped, humanoid, fixed_manipulator, ...) | yes | role hints in packs |
| `kinematics` (URDF/USD, DOF) | yes | provenance; reach is in `manipulation` |
| `base` (`type: mobile|fixed`, footprint) | yes | navigation, reach model |
| `locomotion` (nav speed, max step, can_open_doors) | mobile only; forbidden for fixed | travel cost, doors |
| `sensors` (list, or `{include: configs/robots/<id>_sensors.yaml, perception_range_m}`) | ≥ 1 | perception range, sensor requirements |
| `manipulation.arms[]` (reach, payload, mount_xyz, z_range_m, end_effector), `bimanual_payload_kg`, `fine_manipulation`, `door_force_n` | optional | feasibility, payload, kinematics |
| `skills[]` (`name` canonical, `policy` key) | yes | what it offers; registries can add bindings |
| `safety`, `interfaces`, `compute`, `provenance` | yes (safety/provenance) | limits, drivers, where numbers come from |

Validation (`crossbot.core.resume.load_resume`) is structural (pydantic) and semantic (against the skill catalog). Errors
are one line each, for example:

```
configs/robots/resumes/test.yaml: skills.pick: needs >= 1 arm(s), resume has 0
configs/robots/resumes/test.yaml: skills.move_to: use the canonical name 'navigate_to'
configs/robots/resumes/test.yaml: base: a fixed base must not declare locomotion
```

## What the robot gets

* Every catalog skill whose hardware requirements it meets **and** for which a policy resolves: its own `skills[]`,
  a registry `bindings` entry, or an embodiment-generic `defaults` entry whose `applies_to` matches (Nav2 for lidar
  mobile bases, perception survey/inspect, Cloak-style cross-embodiment manipulation marked `planned`).
* Refusals with reasons for the rest (e.g. `needs an end-effector of type [...]`, `weighs 12 kg > payload 4 kg`,
  `outside h1's hand height range`).

## Worked examples (tests)

`tests/test_generalization.py::test_onboarding_by_resume_only` adds `h1.yaml` (Unitree H1 without hands) and
`ur5e_cell.yaml` (fixed UR5e + Robotiq 2F-85 at the datacenter bench) and removes the xArm:

```
python tools/arch/run_symbolic.py --env-pack datacenter --onboard h1 --onboard ur5e_cell=bench --exclude xarm7_bimanual
```

H1 is offered survey/inspect/navigate and refused pick/extract (no end-effector); the UR5e cell takes over the module
swap through the generic Cloak defaults (`planned`), and is refused extraction (one gripper, no binding) and carrying
(fixed base). Registering a trained policy later is a registry edit (`status: verified_sim`, checkpoint, evidence).
