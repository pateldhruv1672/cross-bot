# Attribution draft for the Cross-Bot datasets (DRAFT, licence of the datasets NOT chosen)

Applies to rendered images/videos in `dhruv1672/crossbot-xarm-coffee-rgb`, `-rgbd` and
`dhruv1672/crossbot-g1-tray-delivery-rgbd`. Keep this text with any redistribution of the data, videos or screenshots.

## 3D assets (CC-BY-4.0, https://creativecommons.org/licenses/by/4.0/)
- **To Go Cup (D00864)** by Palatial Platforms, PalatialSim/palatial-nv-asset-library @ 69a87329036c
  (https://huggingface.co/datasets/PalatialSim/palatial-nv-asset-library), CC-BY-4.0. **Modified**: the scanned lidded cup
  was split into an open cup and a separate lid, interior and colliders re-derived (`tools/assets/d00864_derive.py`), and
  fill variants (empty / half / full) were added as a rendered liquid surface with payload mass. Not endorsed by the licensor.
- Compact silver espresso machine (D00154), white ceramic mug (D00160), wooden serving tray (D00951): PalatialSim
  SimReady library @ 69a87329036c, CC-BY-4.0 (D00154 scaled to a De'Longhi ESAM3300 envelope).
- Red ceramic coffee mug `dishware_mug_coffee_a01`: nvidia/simready-assets @ 653d91e18201, CC-BY-4.0.
- Coffee-lab furniture when that scene is used (see envs/coffee_lab/ASSETS.md): NVIDIA and ForgeCAD SimReady, CC-BY-4.0.

Short form: "3D assets: NVIDIA, PalatialSim (incl. To Go Cup D00864 by Palatial Platforms, modified) and ForgeCAD SimReady
libraries, CC-BY-4.0."

## Robot descriptions (rendered and recorded as joint data; source files are not redistributed)
- Unitree G1 29-DoF with BrainCo Revo2 hands: unitree_ros `g1_with_brainco_hand`, BSD-3-Clause.
- UFactory xArm-7 and xArm gripper: UFactory description from the NVIDIA Isaac Sim asset library (original licence applies;
  USD not redistributed).

## Software
Simulated and rendered with NVIDIA Isaac Sim 6.0; converted with LeRobot 0.7.0 (Apache-2.0).

## Open before release
- Dataset licence: **decision for Dhruv** (must be compatible with the attribution above).
- Verify that table textures and procedural objects in the xArm scenes use no third-party texture files.
