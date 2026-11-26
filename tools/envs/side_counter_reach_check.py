"""Kit-free kinematic reach and access check for a G1 tray-pickup side counter beside the unchanged xArm station.

NOT cuRobo-verified and NOT physics: real xArm7 kinematics from configs/curobo/xarm7_gripper_single.urdf (damped least
squares IK with joint limits), arm links as the cuRobo collision spheres of configs/curobo/xarm7_gripper.yml checked
against boxes (station table, coffee machine, bird-eye stand pole, side counter, tray walls, room walls, nearby props,
the other arm at its home pose). Room, station, props from envs/coffee_lab/layout.yaml; arm bases and home pose from
setup.json.

Counter model ("ordinary counter with a knee/toe recess"): top at 0.784 m (G1 validated counter), front edge 0.04 m in
front of the tray centre toward the G1 (G1 validated slab: tray x -0.04..+0.14, crossbot/robots/g1/tray_sim.py:431-437
@88a5338), so the tray overhangs the front edge by 0.1245 m as in the G1 grasp; depth D behind the front edge, width Wc.
G1 (tray_sim.py:326 @88a5338): torso 0.30 m from the tray centre, facing the tray's long side; standing footprint
0.62 x 0.51 m (hands at the tray ends, toes 0.26 m ahead under the top) plus a 0.62 x 0.80 m walk-in corridor behind it.
xArm placement: cup (D00864 open, h 0.1002) set on the tray floor (0.784 + 0.008); usual side grasp: TCP at 0.75 h, tool
+z horizontal at yaw theta, tool +x up (crossbot/datagen/world.py side_quat). Checked poses per target: place, 0.10 m
back along the approach, 0.05 m above.

Usage: python tools/envs/side_counter_reach_check.py --out <dir> [--jobs 8]
"""
import argparse, json, math, os, sys, time
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
LAY = yaml.safe_load((ROOT / "envs/coffee_lab/layout.yaml").read_text())
SETUP = json.loads((ROOT / "setup.json").read_text())
URDF = ET.fromstring((ROOT / "configs/curobo/xarm7_gripper_single.urdf").read_text())
YML = yaml.safe_load((ROOT / "configs/curobo/xarm7_gripper.yml").read_text())
SPH = (YML.get("robot_cfg") or YML)["kinematics"]["collision_spheres"]

COUNTER_TOP = 0.784; TRAY_FLOOR = 0.008; TRAY_RIM_H = 0.035; TRAY_WALL = 0.014
TRAY_L, TRAY_W = 0.448, 0.329                 # G1 FLAT_TRAY (crossbot/robots/g1/tray.py:47 @88a5338)
FRONT_AHEAD = 0.04                            # counter front edge 0.04 m in front of the tray centre (toward the G1)
TORSO_TO_TRAY = 0.30
CUP_H = 0.1002; TCP_FRAC = 0.75
CUP_TCP_Z = COUNTER_TOP + TRAY_FLOOR + TCP_FRAC * CUP_H
OFFS = [(0.0, 0.0), (0.12, 0.0), (-0.12, 0.0), (0.0, 0.07), (0.0, -0.07)]   # cup on tray: (along long side, across)
MIN_CLEAR = 0.005


def rpy2R(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], [-sp, cp * sr, cp * cr]])


J = {}
for j in URDF.findall("joint"):
    o = j.find("origin"); T = np.eye(4)
    T[:3, :3] = rpy2R(*[float(v) for v in o.get("rpy").split()]); T[:3, 3] = [float(v) for v in o.get("xyz").split()]
    lim = j.find("limit")
    J[j.find("child").get("link")] = {"parent": j.find("parent").get("link"), "T": T, "type": j.get("type"),
                                      "lim": (float(lim.get("lower")), float(lim.get("upper"))) if lim is not None else None}
CHAIN = ["link1", "link2", "link3", "link4", "link5", "link6", "link7", "link_eef", "xarm_gripper_base_link", "link_tcp"]
JL = CHAIN[:7]
LIM = np.array([J[l]["lim"] for l in JL])
HOME = np.radians(SETUP["home_joints_deg"])


def Rz(a):
    c, s = math.cos(a), math.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def fk(q, Tb):
    F = {"link_base": Tb.copy()}; T = Tb.copy(); k = 0
    for l in CHAIN:
        T = T @ J[l]["T"]
        if J[l]["type"] == "revolute":
            R = np.eye(4); R[:3, :3] = Rz(q[k]); T = T @ R; k += 1
        F[l] = T.copy()
    return F


def spheres(F):
    out = []
    for ln, sl in SPH.items():
        if ln in F:
            Tl = F[ln]
        else:                      # gripper finger/knuckle links at their zero drive angle (gripper open), rigid with the base
            jj = J[ln]; Tp = F[jj["parent"]] if jj["parent"] in F else F["xarm_gripper_base_link"] @ J[jj["parent"]]["T"]
            Tl = Tp @ jj["T"]
        for s in sl:
            out.append((ln, (Tl @ np.array(list(s["center"]) + [1.0]))[:3], float(s["radius"])))
    return out


def tcp_target(p, theta):
    d = np.array([math.cos(theta), math.sin(theta), 0.0]); x = np.array([0.0, 0.0, 1.0]); y = np.cross(d, x)
    T = np.eye(4); T[:3, :3] = np.stack([x, y, d], axis=1); T[:3, 3] = p; return T


_rng = np.random.default_rng(0)
SEEDS = [HOME] + [np.clip(HOME + _rng.normal(0, 0.8, 7), LIM[:, 0], LIM[:, 1]) for _ in range(5)]


def ik(Tg, Tb, seeds=SEEDS, iters=120):
    best = None
    for q0 in seeds:
        q = np.array(q0, float)
        for _ in range(iters):
            F = fk(q, Tb); T = F["link_tcp"]; pt = T[:3, 3]; ep = Tg[:3, 3] - pt
            Re = Tg[:3, :3] @ T[:3, :3].T; ang = np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]]) / 2
            if np.linalg.norm(ep) < 1e-4 and np.linalg.norm(ang) < 2e-4:
                break
            Jm = np.zeros((6, 7))
            for k, l in enumerate(JL):
                z = F[l][:3, 2]; Jm[:3, k] = np.cross(z, pt - F[l][:3, 3]); Jm[3:, k] = z
            dq = Jm.T @ np.linalg.solve(Jm @ Jm.T + 0.03 ** 2 * np.eye(6), np.concatenate([ep, ang]))
            q = np.clip(q + np.clip(dq, -0.25, 0.25), LIM[:, 0], LIM[:, 1])
        F = fk(q, Tb); T = F["link_tcp"]
        Re = Tg[:3, :3] @ T[:3, :3].T
        if np.linalg.norm(Tg[:3, 3] - T[:3, 3]) < 0.002 and math.degrees(math.acos(max(-1, min(1, (np.trace(Re) - 1) / 2)))) < 1.0:
            lm = float(np.min(np.minimum(q - LIM[:, 0], LIM[:, 1] - q)))
            if best is None or lm > best[2]:
                best = (q, F, lm)
    return best


# ------------------------------------------------------------------------------------------------- scene
ST = LAY["xarm_station"]; SX, SY = ST["pos"]; RW, RL = LAY["room"]["size"]; A = LAY["assets"]


def obox(cx, cy, sx, sy, yaw=0.0, z0=0.0, z1=0.9, name=""):
    return {"c": np.array([cx, cy], float), "h": np.array([sx / 2, sy / 2]), "yaw": yaw, "z0": z0, "z1": z1, "name": name}


TOP = SETUP["table"]["top_height"]; TS = SETUP["table"]["size"]
TABLE = obox(SX, SY, TS[0], TS[1], 0, 0, TOP, "station_table")
_m = next(i for i in ST["items"] if i["id"] == "coffee_machine"); _md = A[_m["asset"]]["dims"]
MACH = obox(SX + _m["pos"][0], SY + _m["pos"][1], _md[1], _md[0], 0, TOP, TOP + _md[2], "coffee_machine")   # facing 0: depth along x
_be = SETUP.get("bird_eye_stand") or {}
POLE = obox(SX + float((_be.get("clamp") or {}).get("along", -0.2)), SY + TS[1] / 2 - float(_be.get("clamp_inset_m", 0.035)), 0.06, 0.06, 0, TOP, TOP + 0.75, "bird_eye_stand_pole")


def prop_box(p):
    d = A[p["asset"]]["dims"]; yaw = math.radians((p.get("facing") or 0) - (A[p["asset"]].get("front_yaw") or 0))
    return obox(p["pos"][0], p["pos"][1], d[0], d[1], yaw, 0, d[2], p["id"])


PROPS = [prop_box(p) for p in LAY["props"] if p.get("asset") in A and A[p["asset"]].get("dims") and abs(p["pos"][0] - SX) < 2.6 and abs(p["pos"][1] - SY) < 2.0]
WALLS = [obox(-0.5, RL / 2, 1.0, RL + 2, 0, 0, 2.7, "wall_W"), obox(RW + 0.5, RL / 2, 1.0, RL + 2, 0, 0, 2.7, "wall_E"),
         obox(RW / 2, RL + 0.5, RW + 2, 1.0, 0, 0, 2.7, "wall_N"), obox(RW / 2, -0.5, RW + 2, 1.0, 0, 0, 2.7, "wall_S")]
BASES = {s: (np.array([SX + SETUP["arms"][s]["base_xy"][0], SY + SETUP["arms"][s]["base_xy"][1]]), float(SETUP["arms"][s]["yaw_deg"])) for s in ("left", "right")}


def base_T(side):
    b, yw = BASES[side]; T = np.eye(4); T[:3, :3] = Rz(math.radians(yw)); T[:3, 3] = [b[0], b[1], TOP]; return T


OTHER = {s: spheres(fk(HOME, base_T("left" if s == "right" else "right"))) for s in BASES}


def corners(b):
    c, s = math.cos(b["yaw"]), math.sin(b["yaw"]); R = np.array([[c, -s], [s, c]])
    return [b["c"] + R @ np.array([sx * b["h"][0], sy * b["h"][1]]) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]


def overlap(a, b, gap=0.0):
    for bb in (a, b):
        c, s = math.cos(bb["yaw"]), math.sin(bb["yaw"])
        for ax in (np.array([c, s]), np.array([-s, c])):
            pa = [float(ax @ p) for p in corners(a)]; pb = [float(ax @ p) for p in corners(b)]
            if max(pa) + gap <= min(pb) or max(pb) + gap <= min(pa):
                return False
    return True


def in_room(b, m=0.0):
    return all(m <= p[0] <= RW - m and m <= p[1] <= RL - m for p in corners(b))


def sd_box(p, b):
    cs, sn = math.cos(b["yaw"]), math.sin(b["yaw"]); d = p[:2] - b["c"]
    q = np.array([abs(cs * d[0] + sn * d[1]) - b["h"][0], abs(-sn * d[0] + cs * d[1]) - b["h"][1], abs(p[2] - (b["z0"] + b["z1"]) / 2) - (b["z1"] - b["z0"]) / 2])
    return float(np.linalg.norm(np.maximum(q, 0)) + min(max(q), 0))


def layout(tx, ty, phi, D, Wc):
    """phi = direction from the tray centre toward the G1."""
    u = np.array([math.cos(phi), math.sin(phi)]); v = np.array([-u[1], u[0]]); yaw = math.atan2(v[1], v[0])
    front = np.array([tx, ty]) + FRONT_AHEAD * u; cc = front - u * D / 2
    torso = np.array([tx, ty]) + TORSO_TO_TRAY * u
    L = {"tx": tx, "ty": ty, "phi_deg": math.degrees(phi), "D": D, "Wc": Wc, "u": u, "v": v, "yaw": yaw, "torso": torso,
         "counter": obox(cc[0], cc[1], Wc, D, yaw, 0, COUNTER_TOP, "side_counter"),
         "g1": obox(*(torso - u * 0.005), 0.62, 0.51, yaw, 0, 1.3, "g1_standing"),
         "corr": obox(*(torso + u * 0.65), 0.62, 0.80, yaw, 0, 1.3, "g1_walk_in"),
         "tray": obox(tx, ty, TRAY_L, TRAY_W, yaw, COUNTER_TOP, COUNTER_TOP + TRAY_RIM_H, "tray")}
    rims = []
    for k, (a, b_, sx, sy) in enumerate([(0, TRAY_W / 2 - TRAY_WALL / 2, TRAY_L, TRAY_WALL), (0, -TRAY_W / 2 + TRAY_WALL / 2, TRAY_L, TRAY_WALL),
                                         (TRAY_L / 2 - TRAY_WALL / 2, 0, TRAY_WALL, TRAY_W), (-TRAY_L / 2 + TRAY_WALL / 2, 0, TRAY_WALL, TRAY_W)]):
        p = np.array([tx, ty]) + v * a - u * b_
        rims.append(obox(p[0], p[1], sx, sy, yaw, COUNTER_TOP, COUNTER_TOP + TRAY_RIM_H, f"tray_wall_{k}"))
    L["rims"] = rims
    return L


def geo_check(L):
    if not in_room(L["counter"]):
        return "counter outside the room"
    if not in_room(L["g1"], 0.02) or not in_room(L["corr"]):
        return "G1 / walk-in outside the room"
    for b in [TABLE] + PROPS:
        if overlap(L["counter"], b):
            return "counter overlaps " + b["name"]
        if overlap(L["g1"], b, 0.03):
            return "G1 footprint hits " + b["name"]
        if overlap(L["corr"], b):
            return "G1 walk-in hits " + b["name"]
    return None


def clearance(F, side, obst):
    best = (9.0, None, None)
    S = spheres(F)
    for ln, c, r in S:
        for b in obst:
            if b["name"] == "station_table" and ln in ("link_base", "link1"):
                continue
            d = sd_box(c, b) - r
            if d < best[0]:
                best = (d, ln, b["name"])
        if ln != "link_base":
            for n2, c2, r2 in OTHER[side]:
                d = float(np.linalg.norm(c - c2)) - r - r2
                if d < best[0]:
                    best = (d, ln, "other arm " + n2)
    return best


def eval_target(L, side, p, thetas):
    Tb = base_T(side); obst = [TABLE, MACH, POLE, L["counter"]] + L["rims"] + WALLS + PROPS; best = None
    for thd in thetas:
        th = math.radians(thd); d = np.array([math.cos(th), math.sin(th), 0.0]); P = np.array([p[0], p[1], CUP_TCP_Z])
        seeds = SEEDS; rows = []
        for Pp in (P, P - 0.10 * d, P + np.array([0, 0, 0.05])):
            r = ik(tcp_target(Pp, th), Tb, seeds)
            if r is None:
                rows = None; break
            rows.append((r[2], clearance(r[1], side, obst))); seeds = [r[0]] + SEEDS[:2]
        if rows is None:
            continue
        cl = min(x[1][0] for x in rows); lm = min(x[0] for x in rows)
        w = next(x[1] for x in rows if x[1][0] == cl)
        cand = {"theta_deg": thd, "clear_m": round(cl, 4), "joint_limit_margin_rad": round(lm, 3), "closest": [w[1], w[2]]}
        if best is None or cand["clear_m"] > best["clear_m"]:
            best = cand
    return best


def eval_layout(args):
    L, sides, thetas = args
    out = {}
    for side in sides:
        rows = []
        for a, c in OFFS:
            p = np.array([L["tx"], L["ty"]]) + L["v"] * a - L["u"] * c
            rows.append({"offset_m": [a, c], "best": eval_target(L, side, p, thetas)})
        okn = sum(1 for r in rows if r["best"] and r["best"]["clear_m"] >= MIN_CLEAR)
        out[side] = {"targets": rows, "ok": okn, "min_clear_m": min([r["best"]["clear_m"] for r in rows if r["best"]] or [None]) if any(r["best"] for r in rows) else None,
                     "reach_m": round(float(np.linalg.norm(np.array([L["tx"], L["ty"]]) - BASES[side][0])), 3)}
    return L, out


def envelope(side, step=0.05, thetas=range(0, 360, 45)):
    b = BASES[side][0]; pts = []
    for x in np.arange(b[0] - 0.85, b[0] + 0.85 + 1e-9, step):
        for y in np.arange(b[1] - 0.85, b[1] + 0.85 + 1e-9, step):
            if np.hypot(x - b[0], y - b[1]) > 0.85:
                continue
            ok = any(ik(tcp_target(np.array([x, y, CUP_TCP_Z]), math.radians(t)), base_T(side), SEEDS[:3], iters=80) is not None for t in thetas)
            pts.append((float(x), float(y), ok))
    return pts


def _env(side):
    return side, envelope(side)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--depths", default="0.45,0.60"); ap.add_argument("--widths", default="0.90")
    ap.add_argument("--grid", type=float, default=0.05); ap.add_argument("--phi-step", type=int, default=15)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); t0 = time.time()
    import multiprocessing as mp
    geo_reject = {}; cands = []
    for D in [float(x) for x in a.depths.split(",")]:
        for Wc in [float(x) for x in a.widths.split(",")]:
            for tx in np.arange(SX - 2.0, RW + 1e-9, a.grid):
                for ty in np.arange(SY - 1.6, RL + 1e-9, a.grid):
                    sides = [s for s in BASES if np.linalg.norm(np.array([tx, ty]) - BASES[s][0]) <= 0.80]
                    for phd in range(0, 360, a.phi_step):
                        L = layout(float(tx), float(ty), math.radians(phd), D, Wc)
                        why = geo_check(L)
                        if why:
                            k = why.split(" (")[0]; geo_reject[k] = geo_reject.get(k, 0) + 1
                        elif sides:
                            cands.append((L, sides))
                        else:
                            geo_reject["no arm within 0.80 m"] = geo_reject.get("no arm within 0.80 m", 0) + 1
    with mp.get_context("fork").Pool(a.jobs) as pool:
        screened = pool.map(eval_layout, [(L, s, range(0, 360, 30)) for L, s in cands])
        env = dict(pool.map(_env, list(BASES)))
    res = []
    for L, o in screened:
        best_side = max(o, key=lambda s: (o[s]["ok"], o[s]["min_clear_m"] or -9))
        res.append({"tray_centre": [round(L["tx"], 3), round(L["ty"], 3)], "toward_g1_deg": round(L["phi_deg"], 1), "counter_depth_m": L["D"], "counter_width_m": L["Wc"],
                    "g1_torso": [round(float(L["torso"][0]), 3), round(float(L["torso"][1]), 3)], "arms": o, "best_arm": best_side,
                    "targets_ok": o[best_side]["ok"], "min_clear_m": o[best_side]["min_clear_m"]})
    res.sort(key=lambda r: (-r["targets_ok"], -(r["min_clear_m"] or -9)))
    # refine the best few with finer approach yaw
    top = []
    for r in res[:6]:
        L = layout(r["tray_centre"][0], r["tray_centre"][1], math.radians(r["toward_g1_deg"]), r["counter_depth_m"], r["counter_width_m"])
        top.append(eval_layout((L, [r["best_arm"]], range(0, 360, 10)))[1])
    summary = {"kind": "Kit-free kinematic check (URDF IK + cuRobo collision spheres vs boxes); not cuRobo-verified, not physics",
               "n_geometric_candidates": len(cands), "geometric_rejections": geo_reject, "results": res, "top_refined_10deg": top,
               "assumptions": {"counter_top_m": COUNTER_TOP, "front_edge_ahead_of_tray_centre_m": FRONT_AHEAD, "tray_overhang_m": round(TRAY_W / 2 - FRONT_AHEAD, 4),
                               "g1_torso_to_tray_m": TORSO_TO_TRAY, "g1_footprint_m": [0.62, 0.51], "g1_walk_in_m": [0.62, 0.80],
                               "cup_tcp_z_m": round(CUP_TCP_Z, 4), "targets": OFFS, "min_clear_m": MIN_CLEAR, "gripper": "finger links at the open (zero) drive angle"},
               "envelope": {s: [[p[0], p[1]] for p in env[s] if p[2]] for s in env}, "seconds": round(time.time() - t0, 1)}
    (out / "side_counter_reach_check.json").write_text(json.dumps(summary, default=float, indent=1))
    print(json.dumps({"n": len(cands), "rej": geo_reject, "best": res[:5], "s": summary["seconds"]}, default=float)[:4000])


# ------------------------------------------------------------------------------------------- access route + figure
def route_check(L, goal=(5.15, 1.95), res=0.05, radii=(0.28, 0.33, 0.40)):
    """2D: is there a path for a disc of radius r from one step behind the G1 standing pose to a delivery robot pose
    (layout deliveries table_b)? 0.28 ~ G1 walking empty-handed, 0.33 ~ carrying the tray (hands 0.31 off the centre line)."""
    from scipy import ndimage
    gx = np.arange(0, RW + 1e-9, res); gy = np.arange(0, RL + 1e-9, res); XX, YY = np.meshgrid(gx, gy, indexing="ij")
    occ = np.zeros(XX.shape, bool)
    obs = [prop_box(p) for p in LAY["props"] if A.get(p["asset"], {}).get("dims") and (p["pos"][2] if len(p["pos"]) > 2 else 0.0) <= 1.2]
    for b in obs + [TABLE, L["counter"]]:
        cs, sn = math.cos(b["yaw"]), math.sin(b["yaw"]); dx, dy = XX - b["c"][0], YY - b["c"][1]
        occ |= (np.abs(cs * dx + sn * dy) <= b["h"][0]) & (np.abs(-sn * dx + cs * dy) <= b["h"][1])
    occ[0, :] = occ[-1, :] = occ[:, 0] = occ[:, -1] = True
    dist = ndimage.distance_transform_edt(~occ) * res
    s = L["torso"] + 0.35 * L["u"]; ij = lambda p: (int(round(p[0] / res)), int(round(p[1] / res)))
    out = {}
    for r in radii:
        lab, _ = ndimage.label(dist >= r); out[str(r)] = bool(lab[ij(s)] != 0 and lab[ij(s)] == lab[ij(goal)])
    return {"start": [round(float(s[0]), 3), round(float(s[1]), 3)], "goal": list(goal), "route_ok_by_radius_m": out}


def figure(summary, best, path, notes=()):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon, Circle
    fig, ax = plt.subplots(figsize=(11, 8.2), dpi=150)
    def poly(b, z=2, **kw):
        ax.add_patch(Polygon(corners(b), closed=True, zorder=z, **kw))
    ax.add_patch(Polygon([(0, 0), (RW, 0), (RW, RL), (0, RL)], closed=True, fill=False, lw=2.5, ec="#3f3f46", zorder=1))
    poly(TABLE, z=1, fc="#e4e4e7", ec="#52525b", lw=1.2, alpha=0.6); ax.annotate("station table 0.90 m", (5.25, 10.88), fontsize=8)
    poly(MACH, z=3, fc="#a1a1aa", ec="#3f3f46"); ax.annotate("machine", (4.56, 10.98), fontsize=8)
    for p in LAY["props"]:
        if A.get(p["asset"], {}).get("dims") and p["pos"][0] > 2.3 and p["pos"][1] > 9.3:
            b = prop_box(p); poly(b, z=2, fc="#f4f4f5", ec="#71717a", ls="--")
            if p["id"] in ("fridge", "plant_ne"):
                ax.annotate(p["id"], b["c"], fontsize=7, ha="center", color="#52525b", zorder=6)
    for s, col in (("left", "#2563eb"), ("right", "#dc2626")):
        pts = np.array(summary["envelope"][s])
        if len(pts):
            ax.scatter(pts[:, 0], pts[:, 1], s=9, c=col, alpha=0.20, marker="s", lw=0, zorder=2, label=f"{s} arm IK-reachable (side grasp, TCP z {CUP_TCP_Z:.3f} m)")
        b = BASES[s][0]; ax.add_patch(Circle(b, 0.05, color=col, zorder=7)); ax.annotate(f"{s} arm base", b + np.array([-0.18, -0.13]), fontsize=8, color=col, zorder=7)
    for r in summary["results"]:
        ax.plot(*r["tray_centre"], marker="o", ms=3.5, color="#16a34a" if r["targets_ok"] == 5 else "#a3a3a3", alpha=0.8, zorder=5, ls="none")
    ax.plot([], [], "o", color="#16a34a", ms=4, label="tray centre: 5/5 cup targets OK"); ax.plot([], [], "o", color="#a3a3a3", ms=4, label="tray centre: < 5/5")
    L = layout(best["tray_centre"][0], best["tray_centre"][1], math.radians(best["toward_g1_deg"]), best["counter_depth_m"], best["counter_width_m"])
    poly(L["counter"], z=3, fc="#fde68a", ec="#a16207", lw=1.4, alpha=0.9); poly(L["tray"], z=4, fc="#d6b98c", ec="#7c4a1e", lw=1.2, alpha=0.9)
    poly(L["g1"], z=4, fc="#bfdbfe", ec="#1d4ed8", lw=1.2, alpha=0.55); poly(L["corr"], z=4, fc="none", ec="#1d4ed8", ls=":", lw=1.2)
    ax.annotate("side counter, top 0.784 m", (5.86, 12.72), fontsize=8, color="#a16207", zorder=8)
    ax.annotate("G1 standing (toes under the top)\n+ walk-in space (dotted)", (4.52, 12.62), fontsize=8, color="#1d4ed8", zorder=8)
    for a_, c_ in OFFS:
        p = np.array(best["tray_centre"]) + L["v"] * a_ - L["u"] * c_; ax.plot(*p, "kx", ms=5, zorder=8)
    ax.plot([4.004, 4.535], [12.047, 11.705], color="#b91c1c", lw=2, zorder=8)
    ax.annotate("0.63 m: only exit from\nthe strip behind the arms", (3.62, 11.78), fontsize=8, color="#b91c1c", zorder=8)
    ax.annotate("", xy=(RW, 11.25), xytext=(6.365, 11.25), arrowprops=dict(arrowstyle="<->", color="#b91c1c"), zorder=8)
    ax.annotate("0.34 m", (6.39, 11.30), fontsize=8, color="#b91c1c", zorder=8)
    ax.set_xlim(2.4, RW + 0.15); ax.set_ylim(9.4, RL + 0.15); ax.set_aspect("equal"); ax.grid(alpha=0.2)
    ax.set_xlabel("world x (m)"); ax.set_ylabel("world y (m)")
    ax.set_title("Side-counter reach check, coffee_lab layout (Kit-free kinematics: URDF IK + collision spheres; not cuRobo, not physics)", fontsize=9.5)
    ax.legend(loc="lower right", fontsize=7, framealpha=0.95)
    if notes:
        ax.text(2.45, 9.47, "\n".join(notes), fontsize=7.2, va="bottom", ha="left", bbox=dict(fc="white", ec="#d4d4d8"), zorder=9)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def figure_main(argv):
    ap = argparse.ArgumentParser(); ap.add_argument("--from-json", required=True); ap.add_argument("--png", required=True)
    a = ap.parse_args(argv)
    S = json.loads(Path(a.from_json).read_text())
    full = [r for r in S["results"] if r["targets_ok"] == 5]
    for r in full:
        L = layout(r["tray_centre"][0], r["tray_centre"][1], math.radians(r["toward_g1_deg"]), r["counter_depth_m"], r["counter_width_m"])
        r["route"] = route_check(L)
    best = sorted(full, key=lambda r: (-int(r["route"]["route_ok_by_radius_m"]["0.33"]), -int(r["route"]["route_ok_by_radius_m"]["0.28"]), -(r["min_clear_m"] or 0), r["counter_depth_m"] != 0.45))[0] if full else S["results"][0]
    S["routes"] = [{k: r[k] for k in ("tray_centre", "toward_g1_deg", "counter_depth_m", "best_arm", "min_clear_m", "route")} for r in full]
    S["best"] = best
    Path(a.from_json).write_text(json.dumps(S, default=float, indent=1))
    notes = [f"best: {best['best_arm']} arm, tray centre {best['tray_centre']}, G1 torso {best['g1_torso']}, counter depth {best['counter_depth_m']} m",
             f"IK {best['targets_ok']}/5 cup targets (centre, +/-0.12 long, +/-0.07 across), min clearance {best['min_clear_m'] * 1000:.1f} mm",
             "route out to the seating area: " + ", ".join(f"{'empty-handed' if k == '0.28' else 'carrying tray' if k == '0.33' else 'r ' + k}: {'yes' if v else 'NO'}"
                                                          for k, v in best.get("route", {}).get("route_ok_by_radius_m", {}).items()),
             "x: cup placement targets; tray overhangs the counter front by 0.125 m (G1 validated grasp)"]
    figure(S, best, a.png, notes)
    print(json.dumps({"best": best, "n_full": len(full)}, default=float)[:3000])


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "figure":
    figure_main(sys.argv[2:]); sys.exit(0)


if __name__ == "__main__":
    main()
