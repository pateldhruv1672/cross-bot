# Cloak integration (xArm-7)

Cloak (Stanford TML) deploys a DROID/Franka-trained pi0.5 on other embodiments zero-shot by masking the end-effector in the wrist image and retargeting the two fingertip poses with FK/IK.

These patches apply on upstream commit `f0b60ee` (`Document inference quickstart in README`):

1. `0001` deps: TensorFlow made x86_64-only (training/preprocessing only) so policy serving installs on aarch64 (DGX Spark).
2. `0002` uv.lock for the aarch64 serving install.
3. `0003` xArm-7 + xArm gripper embodiment: `assets/xarm7_gripper` (Menagerie model with fingertip sites), `XArm7IKTransform` (DROID (T,8) -> 7 xArm joints + gripper scalar), mask renderer, mask transform with the UFactory Camera Stand 2 extrinsics, registered as `xarm7`; check scripts in `scripts/xarm7_checks/`.

```bash
./apply.sh ~/Dhruv/cloak      # clones upstream if missing, checks out f0b60ee on branch xarm7, applies patches
cd ~/Dhruv/cloak && uv sync
```

Serve: `bridge/spark/serve_policy.sh` (uses `--embodiment xarm7 --open-loop-horizon 8`).

Key finding: with the flat UFactory stand the gripper covers 0.1% of the wrist image (DROID's Robotiq: 19.3%); a DROID-equivalent camera pose on the xArm gives 27.6%. Whether the flat stand is usable with Cloak is an open experiment (TODO.md, E2).
