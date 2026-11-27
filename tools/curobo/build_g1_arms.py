"""Build the cuRobo robot config for the G1 arms (both arms, 14 DOF, base torso_link) with Revo2 hand collision spheres.

1. `extract`: from the vendored official URDF (crossbot/robots/g1/data/g1_29dof_mode_15_brainco_hand.urdf, identical joints to
   unitreerobotics/unitree_ros robots/g1_with_brainco_hand @ed38038) keep the torso_link subtree (arms, Revo2 hands, head,
   sensors) with torso_link as the root, and fold every hand joint into a fixed joint at a given finger pose (default: open,
   all finger joints at 0; tip joints at 0). The legs and waist are not part of the plan: the arms are
   planned in torso_link, which the G1 code already uses for its targets (ik.py).
   -> configs/curobo/g1_arms.urdf (meshes referenced as meshes/<name>.STL, the unitree_ros layout)
2. `fit` (cuRobo env on the Spark): cuRobo RobotBuilder fits collision spheres to the official STL meshes of every link
   (MorphIt, no metrics pass), computes the self-collision matrix by sampling, tool frames = both wrist_yaw links.
   -> configs/curobo/g1_arms.yml
3. `cover`: hand links re-covered with k-means spheres from the same meshes (see cover_hands), logo decal dropped.

    python tools/curobo/build_g1_arms.py extract
    ~/Dhruv/envs/curobo/bin/python tools/curobo/build_g1_arms.py fit --asset-path ~/Dhruv/third_party/unitree_ros/robots/g1_with_brainco_hand
"""
import argparse, json, math, sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "crossbot/robots/g1/data/g1_29dof_mode_15_brainco_hand.urdf"
OUT_URDF = ROOT / "configs/curobo/g1_arms.urdf"
OUT_YML = ROOT / "configs/curobo/g1_arms.yml"
FINGER_KEYS = ("thumb", "index", "middle", "ring", "pinky")
TOOL_FRAMES = ["left_wrist_yaw_link", "right_wrist_yaw_link"]


def _rpy_R(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], [-sp, cp * sr, cp * cr]])


def _R_rpy(R):
    p = math.asin(max(-1.0, min(1.0, -R[2, 0])))
    if abs(math.cos(p)) > 1e-9:
        return math.atan2(R[2, 1], R[2, 2]), p, math.atan2(R[1, 0], R[0, 0])
    return math.atan2(-R[1, 2], R[1, 1]), p, 0.0


def _axis_R(a, q):
    a = np.asarray(a, float); a = a / np.linalg.norm(a); K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(q) * K + (1 - math.cos(q)) * (K @ K)


def extract(finger=0.0, out=OUT_URDF):
    """finger: fraction 0 (open) .. 1 (closed) of each finger joint's range."""
    t = ET.parse(SRC); r = t.getroot()
    joints = r.findall("joint"); links = {l.get("name"): l for l in r.findall("link")}
    kids = {}
    for j in joints:
        kids.setdefault(j.find("parent").get("link"), []).append(j)
    keep_l, keep_j = ["torso_link"], []
    stack = ["torso_link"]
    while stack:
        l = stack.pop()
        for j in kids.get(l, []):
            keep_j.append(j); c = j.find("child").get("link"); keep_l.append(c); stack.append(c)
    folded = {}
    for j in keep_j:
        n = j.get("name")
        if any(k in n for k in FINGER_KEYS) and j.get("type") in ("revolute", "continuous", "prismatic"):
            lim = j.find("limit"); lo, hi = float(lim.get("lower")), float(lim.get("upper"))
            # tip joints carry no range (right [0, 0], left index/middle/ring/pinky [1, 1] with effort/velocity 1: a copy slip in
            # the official file, not a 57 deg bend); the fingertip pads are rigid, folded at 0 on both hands
            v = 0.0 if hi <= lo else lo + finger * (hi - lo)
            o = j.find("origin"); xyz = o.get("xyz", "0 0 0"); rpy = [float(x) for x in o.get("rpy", "0 0 0").split()]
            ax = [float(x) for x in j.find("axis").get("xyz").split()]
            Rn = _rpy_R(*rpy) @ _axis_R(ax, v)
            o.set("rpy", " ".join("%.9g" % x for x in _R_rpy(Rn)))
            j.set("type", "fixed")
            for tag in ("axis", "limit", "mimic", "dynamics"):
                for e in j.findall(tag):
                    j.remove(e)
            folded[n] = round(v, 4)
    new = ET.Element("robot", {"name": "g1_arms_revo2"})
    for l in keep_l:
        new.append(links[l])
    for j in keep_j:
        new.append(j)
    ET.ElementTree(new).write(out, encoding="unicode")
    n_act = sum(1 for j in keep_j if j.get("type") != "fixed")
    print(f"[extract] {out}: {len(keep_l)} links, {len(keep_j)} joints ({n_act} actuated), {len(folded)} finger joints fixed at {finger:.2f} of range")
    return folded


def fit(asset_path, density=1.0, samples=400, out=OUT_YML):
    import resource, time, torch
    np.random.seed(7); torch.manual_seed(7)
    from curobo.robot_builder import RobotBuilder
    t0 = time.time()
    b = RobotBuilder(urdf_path=str(OUT_URDF), asset_path=str(asset_path), tool_frames=TOOL_FRAMES)
    b.fit_collision_spheres(sphere_density=density, compute_metrics=False)
    print(f"[fit] spheres {b.num_spheres} on {len(b.collision_link_names)} links t={time.time()-t0:.0f}s", flush=True)
    b.compute_collision_matrix(prune_collisions=True, num_samples=samples)
    cfg = b.build(); b.save(cfg, str(out))
    print(f"[fit] saved {out} maxrss={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024} MB t={time.time()-t0:.0f}s", flush=True)


HAND_KEYS = FINGER_KEYS + ("base_link", "base2_link", "_tip")


def cover_hands(asset_path, yml=OUT_YML, max_k=8, target_mm=6.0):
    """Replace the spheres of the Revo2 hand links by k-means covering spheres fitted to the official meshes: every surface
    sample lies inside a sphere (radius = max member distance), k grows until the protrusion bound (radius minus the
    cluster's mean member distance) is <= target_mm or k = max_k. RobotBuilder's surface-sampling fallback had put the
    fingertip spheres 6-11 cm off the tip meshes (protrusion check in tools/curobo/g1_arms_replay.py). The logo decal (a
    thin shell on the torso) gets no spheres: the torso spheres cover it."""
    import yaml, trimesh
    import importlib.util as ilu
    spec = ilu.spec_from_file_location("g1_model_b", ROOT / "crossbot/robots/g1/model.py"); mm = ilu.module_from_spec(spec)
    sys.modules["g1_model_b"] = mm; spec.loader.exec_module(mm); rpy_matrix = mm.rpy_matrix      # by file: no package init (pydantic)
    y = yaml.safe_load(Path(yml).read_text()); cs = y["kinematics"]["collision_spheres"]
    r = ET.parse(OUT_URDF).getroot(); report = {}
    for l in r.findall("link"):
        n = l.get("name"); c = l.find("collision")
        if n == "logo_link":
            cs[n] = []; report[n] = "removed"; continue
        if not any(k in n for k in HAND_KEYS) or c is None or c.find("geometry/mesh") is None or not n.startswith(("left_", "right_")):
            continue
        m = trimesh.load(Path(asset_path) / c.find("geometry/mesh").get("filename"), force="mesh")
        o = c.find("origin"); xyz = [float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()]
        rpy = [float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
        P = np.vstack([m.vertices, trimesh.sample.sample_surface(m, 2000, seed=0)[0]]) @ rpy_matrix(*rpy).T + np.asarray(xyz)
        best = None
        for k in range(1, max_k + 1):
            C = P[np.random.default_rng(k).choice(len(P), k, replace=False)]
            for _ in range(30):
                lab = np.argmin(((P[:, None] - C[None]) ** 2).sum(-1), 1)
                C = np.array([P[lab == i].mean(0) if (lab == i).any() else C[i] for i in range(k)])
            sph = []; prot = 0.0
            for i in range(k):
                Q = P[lab == i]
                if not len(Q):
                    continue
                d = np.linalg.norm(Q - C[i], axis=1); rr = float(d.max()) + 0.001
                sph.append({"center": C[i].round(6).tolist(), "radius": round(rr, 6)}); prot = max(prot, rr - float(d.mean()))
            best = (sph, prot)
            if prot * 1e3 <= target_mm:
                break
        cs[n] = best[0]; report[n] = {"k": len(best[0]), "protrusion_bound_mm": round(best[1] * 1e3, 1)}
    Path(yml).write_text(yaml.safe_dump(y, sort_keys=False))
    print("[cover] hands:", json.dumps(report))
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["extract", "fit", "cover"])
    ap.add_argument("--finger", type=float, default=0.0); ap.add_argument("--asset-path"); ap.add_argument("--density", type=float, default=1.0)
    ap.add_argument("--samples", type=int, default=400)
    a = ap.parse_args()
    if a.cmd == "extract":
        extract(a.finger)
    elif a.cmd == "fit":
        fit(a.asset_path, a.density, a.samples)
    else:
        cover_hands(a.asset_path)
