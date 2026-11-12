# Bimanual datasets and task suites for the xArm-7 coffee station

Checked 2026-11-11 (Mana data-pipeline agent). Purpose: decide what existing data can pretrain or co-train pi0.5 / GR00T for
our bench (two UFactory xArm-7 + xArm parallel gripper, three D435i: two flat-mounted wrist cameras, one bird-eye) and which
task designs to borrow. Facts come from the linked dataset cards / docs on the check date; sizes are the cards' totals.

**Bottom line:** no public dataset contains our embodiment (xArm-7 + xArm gripper, flat wrist mount) or the De'Longhi
Magnifica panel. Everything below is usable only as **co-training data or task inspiration**, not as direct training data
for our action space. Our own simulated episodes (this pipeline) stay the primary source; real teleoperated episodes
(xarm-teleop, v1 format) are the target-domain data.

| Dataset / suite | Embodiment | Tasks relevant to us | Format | License | Size | Use for our xArm-7 |
|---|---|---|---|---|---|---|
| [RoboTwin 2.0](https://robotwin-platform.github.io/doc/) ([LeRobot copy](https://huggingface.co/docs/lerobot/en/robotwin), [raw](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0)) | 5 dual-arm platforms (Aloha-AgileX default, ARX-X5, Franka, Piper, UR5); SAPIEN sim | 50 bimanual tasks incl. `click_bell` / `press_stapler` (button press), `handover_block`/`handover_mic`, `place_cup`-style pick-place, `lift_pot`, `stack_bowls`; strong domain randomization (clutter, light, texture, table height, language) | LeRobot v3.0 (`lerobot/robotwin_unified`); raw HDF5 + cuRobo-planned experts | Apache-2.0 | 100k+ trajectories, 79.6 GB (LeRobot); 1.53 TB raw repo | **Co-training + design template.** Closest in spirit (cuRobo experts, randomization, 3 cameras incl. two wrist). Joint actions are for other arms; usable via EEF-space actions only. |
| [GR00T X-Embodiment-Sim](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim) | bimanual Panda (gripper / hand), GR1 humanoid, single Panda, G1 | `bimanual_panda_gripper.{Threading,Transport,ThreePieceAssembly}`, `bimanual_panda_hand.{LiftTray,BoxCleanup,DrawerCleanup}`, `gr1_full_upper_body.Coffee` (pod into machine) | GR00T-flavoured LeRobot v2 (`meta/modality.json`) | CC-BY-4.0 | 345k trajectories, 1.91 TB total; bimanual subsets 1k traj each (Transport 7.1 GB) | **Co-training for GR00T** (already in its native format, also our converter's reference fixture). Not retargetable to xArm joints. |
| [DexMimicGen](https://dexmimicgen.github.io/) ([data](https://huggingface.co/datasets/MimicGen/dexmimicgen_datasets)) | bimanual Panda + dexterous hands, GR1; robosuite | `two_arm_coffee` (pod insert + lid), `two_arm_lift_tray`, `two_arm_transport`, pouring | robomimic HDF5 | CC BY-NC-SA 4.0 (HF card) | 9 tasks, 20k+ demos, 59.9 GB | **Method inspiration** (generate many demos from few seeds by object-centric segment transforms). Same idea as Isaac Lab Mimic. Non-commercial licence: not downloaded. |
| Isaac Lab Mimic (Isaac Lab 3) | Franka / GR1 in Isaac Lab | stack, nut pour, exhaust pipe | HDF5 -> LeRobot | BSD-3 (code) | generator, not a dataset | **Optional data multiplier** later: annotate subtask boundaries in our cuRobo episodes and let Mimic synthesise variants. Not needed while cuRobo experts are cheap. |
| [BiGym](https://github.com/NeuracoreAI/bigym) | Unitree H1 + grippers (mobile bimanual), MuJoCo | 40 home tasks: `FlipCup`, `MovePlate`, `DishwasherLoadCups`, `PutCups`, ... | own demo store (RGB + depth, 3 cameras) | Apache-2.0 | human demos per task | Task inspiration (cup handling); embodiment too different for direct use. |
| [ALOHA sim](https://github.com/tonyzhaozh/act) (openpi `aloha_sim`) | ALOHA ViperX 6-DoF pair, MuJoCo | `transfer_cube` (handover), `insertion` | HDF5 / LeRobot (`lerobot/aloha_sim_*`) | MIT | 50 scripted + 50 human episodes per task, small | Handover reference; smoke test for openpi training. |
| [RoboCasa365](https://github.com/robocasa/robocasa) | Panda on Omron mobile base (single arm) | `CoffeePressButton`, `CoffeeSetupMug`, `CoffeeServeMug`, `TurnOnMicrowave` | LeRobot v3 (community openpi conversions exist) | MIT | 2,200+ h of demos | **Best coffee-task reference** (button press, mug under dispenser) but single-arm. Co-training candidate for the coffee semantics. |
| [LIBERO](https://libero-project.github.io/) | single Franka | 130 tabletop tasks incl. mugs, moka pot on stove | LeRobot (`lerobot/libero`, openpi) | MIT | ~1.9 GB (LeRobot copy) | openpi baseline/sanity data only. |
| [AgiBot World](https://huggingface.co/datasets/agibot-world/AgiBotWorld-Beta) (Alpha/Beta/2026) | AgiBot G1/G2 dual-arm, real | 200+ task types incl. service / kitchen | LeRobot v2.1 (2026), own format | CC BY-NC-SA 4.0, gated | 1M traj, ~43.8 TB (Beta) | Real bimanual co-training only; NC licence and size: not downloaded. |
| [DROID](https://droid-dataset.github.io/) | single Franka + Robotiq, real | many kitchen pick-place | RLDS | CC-BY-4.0 | 76k traj, ~1.7 TB | Already inside pi0.5-DROID / Cloak. Wrist pose very different from our flat mount (see Cloak notes). |
| [Open X-Embodiment](https://robotics-transformer-x.github.io/) | 22 embodiments | mixed | RLDS | per-dataset licences | ~1M traj | Already in pi0 / GR00T pretraining; nothing xArm-bimanual. (Contains xArm single-arm subsets, e.g. UCSD/`utokyo_xarm_*`, different gripper and cameras.) |

## Coffee machine / button / cup coverage

* Button press: RoboTwin `click_bell`, `press_stapler`; RoboCasa `CoffeePressButton`, `TurnOnMicrowave`. None model a
  Magnifica panel; ours must be built (articulated buttons, see `crossbot/datagen/machine.py`).
* Cup under spout: RoboCasa `CoffeeSetupMug`; DexMimicGen / GR00T-sim `Coffee` is a pod-insertion task, not cup placement.
* Bimanual handover: RoboTwin `handover_block`, ALOHA `transfer_cube`.
* Tray: GR00T-sim / DexMimicGen `LiftTray` (two hands lift), RoboTwin `lift_pot`.

## Base checkpoints (for the converter / dataloader check and later fine-tuning)

| Model | Checkpoint | Licence | Size | Status here |
|---|---|---|---|---|
| pi0.5 base | `gs://openpi-assets/checkpoints/pi05_base` (openpi README) | Gemma-derived weights under openpi terms (Apache-2.0 code) | 12.4 GB (29 objects, GCS listing 2026-11-11) | not downloaded: dataloader verification does not need weights |
| pi0.5 DROID / Cloak-VLA | `~/Dhruv/checkpoints/cloak_vla` (already on the Spark, 84 GB zipped) | Cloak / openpi | 84 GB | present, not extracted |
| GR00T N1.7 | `nvidia/GR00T-N1.7-3B` (Isaac-GR00T README) | NVIDIA Open Model License (code Apache-2.0) | 6.9 GB (HF listing 2026-11-11), not gated | not downloaded: dataloader check needs no weights |

## Recommendation

1. **Primary data = our own Isaac episodes** (this pipeline): exact embodiment, cameras, mount, and the Magnifica panel.
2. **Download now (small, permissive):** GR00T-sim `bimanual_panda_gripper.Threading` metadata + 5 episodes (CC-BY-4.0,
   a few hundred MB) as the reference fixture for the GR00T converter / dataloader test. Nothing else yet.
3. **Next, when training starts:** RoboTwin 2.0 (Apache-2.0, 79.6 GB LeRobot) and RoboCasa365 coffee subsets (MIT) as
   co-training data in EEF-delta action space; compare co-trained vs. own-data-only on the same held-out scenes.
4. **Do not use** AgiBot World or DexMimicGen data (both CC BY-NC-SA 4.0) for anything that may be released.
5. **Borrow designs:** RoboTwin's per-task success checkers and randomization levels (clean / randomized), its cuRobo
   expert structure, and DexMimicGen/Isaac Lab Mimic's subtask segmentation if we later need more data per seed.
