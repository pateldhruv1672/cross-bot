"""SIM-ONLY setting (labelled; nothing here ships to the real xArm): PhysX articulation solver iterations 64 position /
4 velocity on every articulation root under the xArm arm prims (arm and gripper roots), so the simulated joints track their
position drives the way the real servo does (Isaac Sim manipulator guidance). Gravity, drive gains and limits are not touched.
Approved by Dhruv 2026-11-29 16:28 (rootFixPlan / orig15 F-TRACK). CROSSBOT_XARM_SOLVER_ITERS=off only reports (labelled comparison)."""
import os

SOLVER_POS_ITERS, SOLVER_VEL_ITERS = 64, 4
LABEL = "SIM-ONLY: PhysX articulation solver iterations 64/4 on the xArm roots (simulator fidelity, not robot behaviour)"


def apply(stage, arm_paths):
    from pxr import Usd, UsdPhysics, PhysxSchema
    on = os.environ.get("CROSSBOT_XARM_SOLVER_ITERS", "64_4") != "off"
    out = {"label": LABEL, "applied": on, "roots": []}
    for ap in arm_paths:
        root = stage.GetPrimAtPath(ap)
        if not root:
            continue
        for prim in Usd.PrimRange(root):
            if not prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                continue
            api = PhysxSchema.PhysxArticulationAPI.Apply(prim)
            row = {"path": str(prim.GetPath()), "before": {"pos_iters": api.GetSolverPositionIterationCountAttr().Get(),
                                                            "vel_iters": api.GetSolverVelocityIterationCountAttr().Get(),
                                                            "sleep_threshold": api.GetSleepThresholdAttr().Get(),
                                                            "stabilization_threshold": api.GetStabilizationThresholdAttr().Get()}}
            if on:
                api.CreateSolverPositionIterationCountAttr().Set(SOLVER_POS_ITERS); api.CreateSolverVelocityIterationCountAttr().Set(SOLVER_VEL_ITERS)
                row["after"] = {"pos_iters": SOLVER_POS_ITERS, "vel_iters": SOLVER_VEL_ITERS}
            out["roots"].append(row)
    return out
