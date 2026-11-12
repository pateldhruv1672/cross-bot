"""Headless numeric check of the MID-360 and L1 RTX lidar profiles in Isaac Sim 6 (DGX Spark).

A closed box room with known walls is built; each lidar is placed at a known pose (optionally with its real URDF mount
rotation) and every return is compared with the analytic ray/box intersection. Reports points per scan, vertical and
horizontal coverage, range error, per-point time span and the minimum range. Writes a JSON report.

    ~/Dhruv/IsaacSim/_build/linux-aarch64/release/python.sh crossbot/sensors/isaac_lidar_check.py --out runs/sensors/lidar_check.json
    (add --near for the blind-zone test: the lidar sits inside a 0.16 m box)
This is a non-visual check; use the rig builder in a visible Isaac window to watch the sensors.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(ROOT / "runs/sensors/lidar_check.json"))
ap.add_argument("--near", action="store_true", help="blind-zone test: lidar inside a small closed box")
ap.add_argument("--blind-probe", action="store_true", help="add a cube in front of the lidar (room scene) to find the closest returned range")
ap.add_argument("--probe-dist", type=float, default=0.07, help="distance of the probe cube near face [m]")
ap.add_argument("--near-half", type=float, default=0.08, help="half size of the --near box [m]")
ap.add_argument("--frames", type=int, default=12, help="complete scans to evaluate per lidar")
ap.add_argument("--max-updates", type=int, default=900)
ap.add_argument("--no-accumulate", action="store_true", help="per-render-frame partial scans (accumulateOutputs=0)")
ap.add_argument("--cases", default="", help="comma-separated subset of case names")
a, _ = ap.parse_known_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True, "enable_motion_bvh": True})  # RTX lidar needs motion BVH (NVIDIA examples)

import numpy as np  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from omni.replicator.core import Writer  # noqa: E402
from pxr import Gf, UsdGeom  # noqa: E402

sys.path.insert(0, str(ROOT))
from crossbot.sensors.lidar_profiles import PROFILES, expected_points_per_scan, write_assets  # noqa: E402
from crossbot.sensors.specs import rpy_to_matrix, rpy_to_quat_wxyz  # noqa: E402
from isaacsim.sensors.experimental.rtx import Lidar, LidarSensor, parse_generic_model_output_data  # noqa: E402

usda = write_assets(ROOT / "assets" / "lidar_configs")
stage = omni.usd.get_context().get_stage()
UsdGeom.Xform.Define(stage, "/World")

if a.near:
    lo, hi = -np.full(3, a.near_half), np.full(3, a.near_half)
    origin = np.zeros(3)
    wall = 0.01
else:
    lo, hi = np.array([-4.0, -3.0, 0.0]), np.array([4.0, 3.0, 3.0])
    origin = np.array([0.7, -0.4, 1.1])
    wall = 0.1
ctr, ext = (lo + hi) / 2, hi - lo
# six walls whose inner faces are exactly the box faces
for i, (axis, side) in enumerate([(0, -1), (0, 1), (1, -1), (1, 1), (2, -1), (2, 1)]):
    c = ctr.copy()
    c[axis] = (lo if side < 0 else hi)[axis] + side * wall / 2
    size = ext + 2 * wall
    size[axis] = wall
    cube = UsdGeom.Cube.Define(stage, f"/World/wall_{i}")
    cube.GetSizeAttr().Set(1.0)
    x = UsdGeom.XformCommonAPI(cube)
    x.SetTranslate(Gf.Vec3d(*map(float, c)))
    x.SetScale(Gf.Vec3f(*map(float, size)))

if a.blind_probe and not a.near:
    probe = UsdGeom.Cube.Define(stage, "/World/blind_probe")
    side = max(0.04, 0.6 * a.probe_dist)  # subtends ~33 deg so the +-12 deg cone is fully covered
    probe.GetSizeAttr().Set(side)
    UsdGeom.XformCommonAPI(probe).SetTranslate(Gf.Vec3d(float(origin[0] + a.probe_dist + side / 2), float(origin[1]), float(origin[2])))

# (name, profile key, mount rpy) - rpy is the URDF mount rotation on the robot (G1 torso / Go2 base)
CASES = [
    ("mid360_level", "Livox_MID360", (0.0, 0.0, 0.0)),
    ("mid360_g1_mount", "Livox_MID360", (0.0, 0.04014257279586953, 0.0)),
    ("l1_level", "Unitree_L1", (0.0, 0.0, 0.0)),
    ("l1_go2_mount", "Unitree_L1", (0.0, 2.8782, 0.0)),
    ("nvidia_example_rotary", "Example_Rotary", (0.0, 0.0, 0.0)),  # shipped NVIDIA profile, control case only
    ("l1_probe_10hz", "Unitree_L1@10", (0.0, 0.0, 0.0)),  # diagnostic: L1 pattern on a 10 Hz rotor (180 sweeps/s)
]
if a.cases:
    CASES = [c for c in CASES if c[0] in a.cases.split(",")]
else:
    CASES = [c for c in CASES if c[1] in PROFILES]
FRAMES = {}


class GmoCollect(Writer):
    def __init__(self, key: str = ""):
        self.data_structure = "renderProduct"
        self.annotators = [rep.annotators.get("GenericModelOutput")]
        self.key = key
        FRAMES.setdefault(key, [])

    def write(self, data):
        for _rp, rp in data.get("renderProducts", {}).items():
            raw = rp.get("GenericModelOutput")
            if isinstance(raw, dict):
                raw = raw.get("data")
            if raw is None:
                continue
            g = parse_generic_model_output_data(raw)
            if g.numElements > 0 and len(FRAMES[self.key]) < a.frames + 2:
                FRAMES[self.key].append({
                    "az": np.array(g.x, dtype=np.float64), "el": np.array(g.y, dtype=np.float64),
                    "r": np.array(g.z, dtype=np.float64), "t": np.array(g.timeOffsetNs, dtype=np.float64),
                    "emitter": np.array(getattr(g, "emitterId", []), dtype=np.int64),
                    "ts": int(g.timestampNs), "complete": bool(getattr(g, "scanComplete", True))})


rep.WriterRegistry.register(GmoCollect)
sensors = {}
for key, prof, rpy in CASES:
    if "@" in prof:  # diagnostic variant with another rotor rate; sweeps/s scaled so the sweep geometry is kept
        base, hz = prof.split("@")
        vp = PROFILES[base]()
        k = vp["profile"]["patternFiringRateHz"] // vp["profile"]["scanRateBaseHz"]
        vp["profile"]["scanRateBaseHz"], vp["profile"]["patternFiringRateHz"] = int(hz), int(hz) * k
        vpath = Path(a.out).parent / f"{base}_{hz}hz_probe.usda"
        vpath.parent.mkdir(parents=True, exist_ok=True)
        from crossbot.sensors.lidar_profiles import profile_to_usda
        vpath.write_text(profile_to_usda(vp, base))
        usda[prof] = vpath
        PROFILES[prof] = lambda vp=vp: vp
    src = {"config": prof} if prof == "Example_Rotary" else {"usd_path": str(usda[prof])}
    extra_attr = {}
    lid = Lidar.create(f"/World/{key}", **src, translations=np.array([origin]),
                       orientations=np.array([rpy_to_quat_wxyz(rpy)]), aux_output_level="BASIC",
                       accumulate_outputs=not a.no_accumulate)
    s = LidarSensor(lid, annotators=[])
    s.attach_writer("GmoCollect", key=key)
    sensors[key] = s

tl = omni.timeline.get_timeline_interface()
tl.play()
t0 = time.time()
for k in range(a.max_updates):
    app.update()
    if all(len(FRAMES.get(c[0], [])) >= a.frames + 2 for c in CASES):
        break
updates = k + 1


def box_range(o, d):
    """Distance from o (inside the box) along unit rows d to the box boundary."""
    with np.errstate(divide="ignore", invalid="ignore"):
        tl_ = (lo - o) / d
        th_ = (hi - o) / d
    t = np.where(d > 0, th_, np.where(d < 0, tl_, np.inf))
    return t.min(axis=1)


report = {"scene": f"near_box_{2 * a.near_half:.2f}m" if a.near else "room_8x6x3m", "origin": origin.tolist(), "updates": updates,
          "wall_s": round(time.time() - t0, 1), "isaac": "6.0.1 headless",
          "accumulate_outputs": not a.no_accumulate, "cases": {}}
for key, prof, rpy in CASES:
    if prof not in PROFILES:
        n = [len(f["r"]) for f in FRAMES.get(key, [])]
        report["cases"][key] = {"profile": prof, "frames": len(n), "points_per_scan": n}
        print(key, json.dumps(report["cases"][key]), flush=True)
        continue
    p = PROFILES[prof]()
    frames = FRAMES.get(key, [])[2:]  # drop warm-up scans
    R = rpy_to_matrix(rpy)
    out = {"profile": prof, "mount_rpy": list(rpy), "expected_points_per_scan": round(expected_points_per_scan(p), 1),
           "frames": len(frames)}
    if not frames:
        out["error"] = "no lidar output"
        report["cases"][key] = out
        continue
    n = [len(f["r"]) for f in frames]
    az = np.concatenate([f["az"] for f in frames]); el = np.concatenate([f["el"] for f in frames])
    r = np.concatenate([f["r"] for f in frames]); t = np.concatenate([f["t"] for f in frames])
    ca, sa, ce, se = np.cos(np.radians(az)), np.sin(np.radians(az)), np.cos(np.radians(el)), np.sin(np.radians(el))
    d_sensor = np.stack([ce * ca, ce * sa, se], 1)
    d_world = d_sensor @ R.T
    r_exp = box_range(origin, d_world)
    err = r - r_exp
    rel = np.abs(err) / r_exp
    azb = np.floor(np.mod(az, 360.0)).astype(int)
    out.update({
        "points_per_scan": n, "points_per_scan_mean": float(np.mean(n)),
        "points_per_second_from_timestamps": (round(float(sum(n[1:]) / ((frames[-1]["ts"] - frames[0]["ts"]) / 1e9)), 1)
                                              if len(frames) > 1 and frames[-1]["ts"] > frames[0]["ts"] else None),
        "points_per_second_spec": p["crossbot"]["points_per_second"],
        "elevation_deg_min_max": [round(float(el.min()), 2), round(float(el.max()), 2)],
        "azimuth_1deg_bins_covered": int(len(np.unique(azb))),
        "range_m_min_max": [round(float(r.min()), 4), round(float(r.max()), 4)],
        "range_abs_err_m_median": round(float(np.median(np.abs(err))), 4),
        "range_abs_err_m_p99": round(float(np.percentile(np.abs(err), 99)), 4),
        "frac_rel_err_gt_2pct": round(float(np.mean(rel > 0.02)), 4),
        "time_offset_ms_max": round(float(t.max() / 1e6), 2),
        "scan_period_ms": round(1000.0 / p["profile"]["scanRateBaseHz"], 2),
        "timestamps_ns": [f["ts"] for f in frames],
        "distinct_points_vs_previous_scan": [
            int(len(np.setdiff1d(np.round(frames[i]["az"], 2) * 1000 + np.round(frames[i]["el"], 2),
                                 np.round(frames[i - 1]["az"], 2) * 1000 + np.round(frames[i - 1]["el"], 2))))
            for i in range(1, len(frames))],
    })
    if a.blind_probe:
        hit = (np.abs(az) < 8) & (np.abs(el) < 8)  # rays towards the probe cube
        out["probe_cone_returns"] = int(hit.sum())
        out["probe_dist_m"] = a.probe_dist
        out["probe_cone_returns_on_probe"] = int((hit & (r < a.probe_dist + 0.05)).sum())
        out["probe_cone_range_min_m"] = round(float(r[hit].min()), 4) if hit.any() else None
    report["cases"][key] = out
    print(key, json.dumps({k: v for k, v in out.items() if k != "timestamps_ns"}), flush=True)

Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps(report, indent=2))
print("REPORT", a.out, flush=True)
tl.stop()
app.close()
