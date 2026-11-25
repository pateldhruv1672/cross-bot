"""Offline evaluation of the ArUco fixture measurement on tag-preview frames (tools/datagen collect/multitable with
CROSSBOT_FIDUCIALS=1 CROSSBOT_TAG_PREVIEW=<dir>). Per rig and per solve (pnp = single-tag IPPE, plane = corners on the
known support plane): per-tag error, fixture pose error and the implied machine cup_place (spout slot) error. Simulator
truth (scene.json) is used ONLY for scoring here.

usage: python tools/perception/tag_eval.py <preview_dir>/t*__* [--json out.json]"""
import argparse, json, math, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from crossbot.perception import fiducials as F


def _yaw(M):
    return math.degrees(math.atan2(M[1, 0], M[0, 0]))


def _dyaw(a, b):
    return round((a - b + 180) % 360 - 180, 2)


def evaluate(tdir: Path, rigs=("bird_eye", "left_wrist", "right_wrist")):
    sc = json.loads((tdir / "scene.json").read_text()); geo = {"machine": sc["machine"], "top": sc["top"]}; scn = {"fixtures": sc["fixtures"]}
    pf = F.parent_frames(geo, scn); tr = {int(k): np.array(v) for k, v in sc["truth"].items()}
    cp = np.r_[np.asarray(sc["machine"]["features"]["cup_place"], float), 1.0]
    out = {}
    for n in rigs:
        f = tdir / f"{n}.npz"
        if not f.exists():
            continue
        z = np.load(f, allow_pickle=True); K = np.asarray(z["K"], float)
        if K.shape != (3, 3):
            raise SystemExit(f"{f}: K is not a 3x3 colour matrix (old preview format)")
        row = {}
        for mode in ("pnp", "plane"):
            dets = F.detect(z["rgb"], K, z["T_world_cam"]) if mode == "pnp" else F.plane_detect(z["rgb"], K, z["T_world_cam"], geo, scn)
            tags = {}
            for d in dets:
                e = d["T_world_tag"][:3, 3] - tr[d["id"]][:3, 3]
                tags[str(d["id"])] = {"xy_mm": round(float(np.linalg.norm(e[:2])) * 1e3, 1), "z_mm": round(float(e[2]) * 1e3, 1),
                                      "yaw_deg": _dyaw(_yaw(d["T_world_tag"]), _yaw(tr[d["id"]])), "side_px": round(d["side_px"], 1),
                                      "reproj_px": round(d["reproj_px"], 3), "range_m": round(d["range_m"], 3)}
            fix = {}
            for p, v in F.fixture_poses(dets, geo, scn).items():
                T = pf[p]; e = np.asarray(v["xyz"]) - T[:3, 3]
                r = {"xy_mm": round(float(np.linalg.norm(e[:2])) * 1e3, 1), "yaw_deg": _dyaw(v["yaw_deg"], _yaw(T)), "n_tags": v["n_tags"]}
                if p == "machine":
                    Tm = F._T(v["xyz"], math.radians(v["yaw_deg"])); c = Tm @ np.linalg.inv(T) @ cp
                    r["cup_place_xy_mm"] = round(float(np.linalg.norm(c[:2] - cp[:2])) * 1e3, 1)
                fix[p] = r
            row[mode] = {"tags": tags, "fixtures": fix}
        out[n] = row
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("dirs", nargs="+"); ap.add_argument("--json", default="")
    a = ap.parse_args()
    res = {Path(d).name: evaluate(Path(d)) for d in a.dirs}
    print(json.dumps(res, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))
