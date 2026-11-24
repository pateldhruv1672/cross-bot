#!/usr/bin/env python3
"""Pre-registered descriptive measurements M1-M7 for S3/S4/S5 on recorded simulation data (docs/strategies/policy_PREREG.md).

  python tools/strategies/policy_repr_stats.py QA.jsonl OUT.json [--split train] [--stride 5] [--mask-root DIR]

Evidence class: recorded Isaac simulation data (press_button QA accept candidates, diagnostic, excluded_from_training).
These are properties of the representations and the data pipeline, NOT policy performance. Train split only by default.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from crossbot.datasets.lerobot_export import load_episode, K3, T_color      # noqa: E402
from crossbot.datasets import policy_inputs as PI                            # noqa: E402

# Cloak nominal UFactory Camera Stand 2 mount (integrations/cloak 0003, openpi.constants), cam-to-gripper-base,
# [x, y, z (m), euler xyz (rad)]; copied here so this tool runs without the Cloak env.
CLOAK_C2G = {"left": [0.0675, -0.0025, 0.0238, 0.0, 0.0, np.pi / 2], "right": [-0.0675, 0.0025, 0.0238, 0.0, 0.0, -np.pi / 2]}


def pct(a, ps=(50, 95, 100)):
    a = np.asarray(a, float); a = a[np.isfinite(a)]
    return {f"p{p}": (float(f"{np.percentile(a, p):.6g}") if a.size else None) for p in ps} | {"n": int(a.size)}   # 6 significant digits


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("qa"); ap.add_argument("out"); ap.add_argument("--split", default="train")
    ap.add_argument("--stride", type=int, default=5); ap.add_argument("--mask-root", default=None); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    from scipy.spatial.transform import Rotation as Rot          # scipy matches Cloak's euler convention exactly
    kin = PI.kinematics(); kin_gb = PI.XArm7Kinematics(tip="xarm_gripper_base_link")
    sel = [q for q in (json.loads(l) for l in open(a.qa)) if q.get("decision") == "accept_candidate" and (a.split == "all" or q["split"] == a.split)]
    if a.limit:
        sel = sel[: a.limit]
    M = {k: [] for k in ("fk_spread_mm", "fk_spread_deg", "inv_pos_m", "inv_rot_rad", "ik_pos_m", "ik_rot_rad", "ik_q_dev_rad",
                         "mount_dev_mm", "mount_dev_deg")}
    act_joint, act_gf = [], []
    pm = {}; masks = {"raw": {}, "dilated": {}}
    t0 = time.time()
    for q in sel:
        ep = load_episode(q["dir"]); rows = ep["rows"][q.get("trim_start", 0):]; meta = ep["meta"]
        arm_act = meta["scene"]["goal"]["arm"]
        for arm in PI.ARMS:
            Tb = [PI.tcp_pose(r["arms"][arm]) @ PI.T_inv(kin.fk(r["arms"][arm]["q"])) for r in rows]
            P = np.array([t[:3, 3] for t in Tb]); M["fk_spread_mm"].append(float(np.ptp(P, 0).max() * 1000))
            M["fk_spread_deg"].append(float(max(np.degrees(np.linalg.norm(PI.R_to_rotvec(Tb[0][:3, :3].T @ t[:3, :3]))) for t in Tb)))
        for i, r in enumerate(rows):
            for arm in PI.ARMS:
                s, ac = r["arms"][arm], r["action"][arm]
                Tc, Tt = kin.fk(s["q"]), kin.fk(ac["q"])
                d = PI.delta_in_current_frame(Tc, Tt); Tr = PI.compose_delta(Tc, d)
                M["inv_pos_m"].append(float(np.linalg.norm(Tr[:3, 3] - Tt[:3, 3])))
                M["inv_rot_rad"].append(float(np.linalg.norm(PI.R_to_rotvec(Tr[:3, :3].T @ Tt[:3, :3]))))
            gf = PI.gripper_frame_values(r, kin); act_gf.append(gf["action"])
            act_joint.append(np.r_[[v for arm in PI.ARMS for v in list(r["action"][arm]["q"]) + [r["action"][arm]["gripper"]]]])
            if i % a.stride:
                continue
            s, ac = r["arms"][arm_act], r["action"][arm_act]
            qi, info = PI.joint_targets_from_gripper_frame(s["q"], gf["action"][7 * PI.ARMS.index(arm_act): 7 * PI.ARMS.index(arm_act) + 7], kin)[0::2]
            M["ik_pos_m"].append(info["pos_err_m"]); M["ik_rot_rad"].append(info["rot_err_rad"])
            M["ik_q_dev_rad"].append(float(np.abs(qi - np.asarray(ac["q"])).max()))
            with np.load(ep["frames"][q.get("trim_start", 0) + i]) as z:
                Te = PI.tcp_pose(s)
                for cam, cm in meta["cameras"].items():
                    p, v = PI.eef_pointmap(z[f"{cam}_aligned_mm"], K3(cm["K_color"]), T_color(r["T_world_cam"][cam]), Te)
                    e = PI.encode_pointmap(p, v); dp, dv = PI.decode_pointmap(e)
                    inr = v & (np.abs(np.nan_to_num(p)) <= PI.POINTMAP["range_m"]).all(-1)
                    err = np.abs(dp[inr] - p[inr]).max(-1) if inr.any() else np.array([])
                    bound_ok = bool((np.abs(dp[inr] - p[inr]) <= PI.quantization_bound(p[inr]) + 1e-6).all()) if inr.any() else True
                    role = "acting_wrist" if cam == f"{arm_act}_wrist" else ("idle_wrist" if cam.endswith("_wrist") else cam)
                    d_ = pm.setdefault(role, {"valid": [], "clipped": [], "q_err_med_mm": [], "q_err_max_mm": [], "bound_ok": True, "median_dist_m": []})
                    d_["valid"].append(float(v.mean())); d_["clipped"].append(float((v & ~inr).sum() / max(v.sum(), 1)))
                    if err.size:
                        d_["q_err_med_mm"].append(float(np.median(err) * 1000)); d_["q_err_max_mm"].append(float(err.max() * 1000))
                        d_["median_dist_m"].append(float(np.median(np.linalg.norm(p[v], axis=-1))))
                    d_["bound_ok"] &= bound_ok
                    if cam.endswith("_wrist"):
                        carm = cam.split("_")[0]; sa = r["arms"][carm]
                        Tgb = PI.tcp_pose(sa) @ PI.T_inv(kin.fk(sa["q"])) @ kin_gb.fk(sa["q"])
                        X = PI.T_inv(Tgb) @ T_color(r["T_world_cam"][cam])
                        nom = CLOAK_C2G[carm]; Rn = Rot.from_euler("xyz", nom[3:]).as_matrix()
                        M["mount_dev_mm"].append(float(np.linalg.norm(X[:3, 3] - nom[:3]) * 1000))
                        M["mount_dev_deg"].append(float(np.degrees(np.linalg.norm(PI.R_to_rotvec(Rn.T @ X[:3, :3])))))
        if a.mask_root:
            sc = PI.load_mask_sidecar(a.mask_root, ep)
            for cam, mk in sc["masks"].items():
                role = "acting_wrist" if cam == f"{arm_act}_wrist" else "idle_wrist"
                for i in range(q.get("trim_start", 0), len(ep["rows"]), a.stride):
                    masks["raw"].setdefault(role, []).append(float(mk[i].mean()))
                    masks["dilated"].setdefault(role, []).append(float(PI.dilate(mk[i], PI.MASK["dilation_k"]).mean()))
    aj, ag = np.array(act_joint), np.array(act_gf)
    out = {"tool": "tools/strategies/policy_repr_stats.py", "evidence_class": "recorded Isaac simulation data (press_button QA accept candidates; diagnostic)",
           "split": a.split, "episodes": len(sel), "stride": a.stride, "seconds": round(time.time() - t0, 1),
           "kinematics": {"urdf": str(PI.XARM7_URDF.relative_to(REPO)), "urdf_sha256": kin.urdf_sha256},
           "M1_fk_vs_recorded_tcp": {"spread_mm": pct(M["fk_spread_mm"]), "spread_deg": pct(M["fk_spread_deg"])},
           "M2_gripper_frame_inverse": {"pos_m": pct(M["inv_pos_m"]), "rot_rad": pct(M["inv_rot_rad"])},
           "M3_ik_to_joints": {"pos_m": pct(M["ik_pos_m"]), "rot_rad": pct(M["ik_rot_rad"]), "joint_dev_from_commanded_rad": pct(M["ik_q_dev_rad"])},
           "M4_action_std": {"joint": dict(zip([f"{a_}_{j}" for a_ in PI.ARMS for j in [f"j{k+1}" for k in range(7)] + ["gripper"]], np.nanstd(aj, 0).round(6).tolist())),
                             "gripper_frame": dict(zip(PI.gripper_frame_names()[1], np.nanstd(ag, 0).round(6).tolist()))},
           "M5_pointmap": {role: {"valid_fraction": pct(d["valid"]), "clipped_fraction_of_valid": pct(d["clipped"]), "quant_err_median_mm": pct(d["q_err_med_mm"]),
                                  "quant_err_max_mm": pct(d["q_err_max_mm"]), "within_bound": d["bound_ok"], "median_point_distance_m": pct(d["median_dist_m"])} for role, d in pm.items()},
           "M6_wrist_mount_vs_cloak_flat_stand": {"dev_mm": pct(M["mount_dev_mm"]), "dev_deg": pct(M["mount_dev_deg"])},
           "M7_gripper_mask_fraction": {k: {role: pct(v, (5, 50, 95, 100)) for role, v in d.items()} for k, d in masks.items()} if a.mask_root else None}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({"episodes": len(sel), "seconds": out["seconds"]}))


if __name__ == "__main__":
    main()
