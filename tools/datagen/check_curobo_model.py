"""Check the cuRobo xArm-7 model against the UFactory USD the twin simulates, and draw its collision spheres.

Stage 1 (repo venv, usd-core, no Isaac):  python tools/datagen/check_curobo_model.py usd --n 200
    walks the PhysX joint chain in assets/ufactory/xarm7/xarm7.usd (+ gripper) for random joint vectors and writes
    link_base -> TCP transforms (TCP = gripper base + scene.TCP_IN_GRIPPER_BASE) to runs/curobo_check/usd_fk.json.
Stage 2 (cuRobo env):  python tools/datagen/check_curobo_model.py curobo
    runs cuRobo forward kinematics with configs/curobo/xarm7_gripper.yml on the same joints, reports position /
    rotation error, and renders the fitted spheres over the link meshes (runs/curobo_check/spheres_*.png).
"""
import json, math, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs" / "curobo_check"
TCP_Z = 0.172          # scene.TCP_IN_GRIPPER_BASE (xarm_gripper.urdf joint_tcp)
LIM = np.radians(np.array([(-360, 360), (-117.972, 120), (-360, 360), (-10.9996, 225), (-360, 360), (-97, 180), (-360, 360)], float))


def quat_to_R(w, x, y, z):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def T_of(p, q):
    T = np.eye(4); T[:3, :3] = quat_to_R(q.GetReal(), *q.GetImaginary()); T[:3, 3] = [p[0], p[1], p[2]]; return T


def rot_axis(axis, a):
    v = {"X": [1, 0, 0], "Y": [0, 1, 0], "Z": [0, 0, 1]}[axis]
    c, s = math.cos(a), math.sin(a); x, y, z = v
    R = np.array([[c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s],
                  [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
                  [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)]])
    T = np.eye(4); T[:3, :3] = R; return T


def usd_stage(n):
    from pxr import Usd, UsdPhysics
    st = Usd.Stage.Open(str(ROOT / "assets/ufactory/xarm7/xarm7.usd"))
    joints = {}
    for prim in st.Traverse():
        if prim.IsA(UsdPhysics.Joint):
            j = UsdPhysics.Joint(prim)
            b0 = j.GetBody0Rel().GetTargets(); b1 = j.GetBody1Rel().GetTargets()
            if not b1: continue
            rec = {"name": prim.GetName(), "b0": b0[0].name if b0 else None, "b1": b1[0].name,
                   "T0": T_of(j.GetLocalPos0Attr().Get(), j.GetLocalRot0Attr().Get()), "T1": T_of(j.GetLocalPos1Attr().Get(), j.GetLocalRot1Attr().Get())}
            if prim.IsA(UsdPhysics.RevoluteJoint):
                rec["axis"] = UsdPhysics.RevoluteJoint(prim).GetAxisAttr().Get()
            joints[rec["b1"]] = rec
    chain = []; link = "xarm_gripper_base_link"
    while link in joints:
        chain.append(joints[link]); link = joints[link]["b0"]
    chain = chain[::-1]
    print("USD chain:", [(c["b0"], c["name"], c["b1"], c.get("axis")) for c in chain])
    rng = np.random.default_rng(0); out = []
    for k in range(n):
        q = rng.uniform(np.maximum(LIM[:, 0], -math.pi), np.minimum(LIM[:, 1], math.pi)) if k else np.zeros(7)
        T = np.eye(4); qi = 0
        for c in chain:
            Tj = rot_axis(c["axis"], q[qi]) if "axis" in c and c["name"].startswith("joint") else np.eye(4)
            if "axis" in c and c["name"].startswith("joint"): qi += 1
            T = T @ c["T0"] @ Tj @ np.linalg.inv(c["T1"])
        Ttcp = T.copy(); Ttcp[:3, 3] = T[:3, 3] + T[:3, :3] @ np.array([0, 0, TCP_Z])
        out.append({"q": q.tolist(), "T_base_tcp": Ttcp.tolist()})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "usd_fk.json").write_text(json.dumps({"root": chain[0]["b0"], "n": n, "samples": out}))
    print("wrote", OUT / "usd_fk.json", "root", chain[0]["b0"], "joints used", sum(1 for c in chain if c["name"].startswith("joint")))


def curobo_stage():
    import torch
    from curobo.kinematics import Kinematics, KinematicsCfg
    from curobo.types import JointState
    cfgp = str(ROOT / "configs/curobo/xarm7_gripper.yml")
    kin = Kinematics(KinematicsCfg.from_robot_yaml_file(cfgp))
    names = kin.joint_names; print("cuRobo joints", names)
    data = json.loads((OUT / "usd_fk.json").read_text())
    Q = torch.zeros(len(data["samples"]), len(names), device="cuda")
    for i, s in enumerate(data["samples"]):
        Q[i, :7] = torch.tensor(s["q"])
    st = kin.compute_kinematics(JointState.from_position(Q, joint_names=names))
    pose = st.tool_poses.get_link_pose("link_tcp")
    P = pose.position.reshape(-1, 3).cpu().numpy(); Qw = pose.quaternion.reshape(-1, 4).cpu().numpy()
    pe, re = [], []
    for i, s in enumerate(data["samples"]):
        T = np.array(s["T_base_tcp"]); R = quat_to_R(*Qw[i])
        pe.append(np.linalg.norm(P[i] - T[:3, 3])); re.append(math.degrees(math.acos(max(-1, min(1, (np.trace(R.T @ T[:3, :3]) - 1) / 2)))))
    rep = {"n": len(pe), "pos_err_mm": {"max": 1000 * max(pe), "median": 1000 * float(np.median(pe))}, "rot_err_deg": {"max": max(re), "median": float(np.median(re))}}
    print("FK USD vs cuRobo:", json.dumps(rep))
    # sphere rendering at three configurations
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, trimesh, yaml, xml.etree.ElementTree as ET
    sp = st.robot_spheres if hasattr(st, "robot_spheres") else None
    cfg = yaml.safe_load(open(cfgp))["kinematics"]
    urdf = ET.parse(cfg["urdf_path"]).getroot()
    meshes = {}
    for l in urdf.findall("link"):
        c = l.find("collision/geometry/mesh")
        if c is not None:
            f = Path(cfg["asset_root_path"]) / c.get("filename").replace("package://", "")
            try: meshes[l.get("name")] = trimesh.load(str(f), force="mesh")
            except Exception as e: print("mesh", l.get("name"), e)
    link_poses = {}
    for ln in meshes:
        try:
            lp = st.get_link_pose(ln) if hasattr(st, "get_link_pose") else None
        except Exception:
            lp = None
        link_poses[ln] = lp
    for idx in (0, 1, 2):
        fig = plt.figure(figsize=(12, 6)); 
        for k, (elev, azim) in enumerate(((20, -60), (5, 30))):
            ax = fig.add_subplot(1, 2, k + 1, projection="3d")
            for ln, m in meshes.items():
                lp = link_poses[ln]
                if lp is None: continue
                p = lp.position.reshape(-1, 3)[idx].cpu().numpy(); q = lp.quaternion.reshape(-1, 4)[idx].cpu().numpy()
                v = (quat_to_R(*q) @ m.vertices.T).T + p
                sel = v[:: max(1, len(v) // 400)]
                ax.scatter(sel[:, 0], sel[:, 1], sel[:, 2], s=0.3, c="0.4")
            S = sp.reshape(Q.shape[0], -1, 4)[idx].cpu().numpy() if sp is not None else np.zeros((0, 4))
            u, w = np.mgrid[0:2 * np.pi:10j, 0:np.pi:6j]
            for x, y, z, r in S:
                if r <= 0: continue
                ax.plot_wireframe(x + r * np.cos(u) * np.sin(w), y + r * np.sin(u) * np.sin(w), z + r * np.cos(w), color="tab:orange", linewidth=0.3)
            ax.view_init(elev, azim); ax.set_box_aspect((1, 1, 1))
            lim = 0.6; ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-0.1, 1.1)
        fig.suptitle(f"xArm-7 + gripper: cuRobo spheres (orange) over link meshes (grey), sample {idx}")
        fig.savefig(OUT / f"spheres_{idx}.png", dpi=110); plt.close(fig)
    rep["spheres"] = int((sp.reshape(Q.shape[0], -1, 4)[0, :, 3] > 0).sum().item()) if sp is not None else None
    (OUT / "report.json").write_text(json.dumps(rep, indent=1)); print("report", rep)


if __name__ == "__main__":
    if sys.argv[1] == "usd":
        usd_stage(int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 200)
    else:
        curobo_stage()
