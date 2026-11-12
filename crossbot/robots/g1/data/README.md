# Vendored G1 description

`g1_29dof_mode_15_brainco_hand.urdf` is copied unchanged from unitree_ros
(`robots/g1_with_brainco_hand/`, BSD-3-Clause, see `LICENSE.unitree_ros`), from the copy on the
lab laptop at `C:/Users/Dhruv/robotics/assets/unitree_ros/robots/g1_with_brainco_hand/`.
Its sibling `g1_revo2_pelvis_root.urdf` differs only in a commented-out floating joint, so only one copy is kept.
Meshes are not vendored; `crossbot.robots.g1.model` uses joints and frames only.
The Isaac USD converted from it lives outside git (Spark `~/Dhruv/assets/g1_revo2/g1_revo2_pelvis_root`).


`hand_collision_points.npz` is DERIVED from the same unitree_ros G1 + BrainCo Revo2 collision meshes (BSD-3-Clause, see
`LICENSE.unitree_ros`): surface points (area-weighted samples plus vertices, 2.5 mm voxel-thinned) of every hand link and
of the elbow / wrist links, in each link's own frame, read from the converted Isaac USD
(Spark `~/Dhruv/assets/g1_revo2/g1_revo2_pelvis_root`, collision prims only). Used by `crossbot.robots.g1.release_plan`.
