"""Offline (pxr only, no Isaac/Kit) collider-geometry check of the under-spout cup reset height.

Builds the machine exactly as CoffeeStationTask.build does (holder at the layout pose and table top, asset yaw =
facing + 90, coffee_station.build_magnifica with the pinned D00154 mesh and its convex-hull colliders), loads each
D00864 size variant's collider hulls from its derived USD, and reports for every layout x scale x xy jitter corner:
the legacy spawn's signed vertical gap (spec drip-tray height) and the collider-derived spawn height
(crossbot.datagen.spawn_height.plan_spawn). Writes JSON evidence; changes nothing.

    python tools/datagen/spawn_height_report.py --out docs/assets/cup_spawn_height/offline_v1/report.json
"""
from __future__ import annotations
import argparse, hashlib, json, subprocess, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tools" / "envs"), str(ROOT / "tools" / "datagen")]


def build_machine(stage, path, x, y, facing, top):
    from pxr import UsdGeom
    import build_coffee_lab as bcl, coffee_station as cs
    mats = {k: bcl._material(stage, k, c, 0.4) for k, c in (("silver", (0.74, 0.75, 0.77)), ("black", (0.03, 0.03, 0.035)),
                                                            ("darkgrey", (0.16, 0.16, 0.17)), ("stand", (0.05, 0.05, 0.055)))}
    holder = UsdGeom.Xform.Define(stage, path)
    bcl._xf(holder, (x, y, top), float(facing) - (-90.0))          # == CoffeeStationTask.build
    cs.build_magnifica(stage, path + "/asset", mats, articulated=True)
    return path


def layouts():
    out = []
    for f in ("docs/assets/multitable/layouts_v1.json", "docs/assets/multitable/layouts_right_v1.json"):
        for l in json.loads((ROOT / f).read_text())["layouts"]:
            out.append({"id": l["id"], "pose": l["pose"], "side": l.get("side", "left"), "file": f})
    return out


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--scales", default="0.75,0.80,0.85,0.90,1.00")
    ap.add_argument("--layouts", default="", help="comma list of layout ids (default: all L0-L7, R0-R7)")
    ap.add_argument("--jitter", type=float, default=0.008, help="SceneSampler under-spout xy jitter half-range (m)")
    ap.add_argument("--clearance", type=float, default=None)
    ap.add_argument("--random", type=int, default=0, help="N uniform jitter samples per layout x scale (SceneSampler: uniform +-jitter per axis) instead of centre + 4 corners")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--yaws", default="0", help="cup yaw values (deg); D00864 colliders are near-symmetric")
    a = ap.parse_args(argv)
    from pxr import Usd, UsdGeom
    from crossbot.datagen import multitable as MT, objects as OBJ, spawn_height as SH
    clearance = a.clearance if a.clearance is not None else SH.DEFAULT_CLEARANCE_M
    scales = [float(s) for s in a.scales.split(",") if s.strip()]
    want = {s.strip() for s in a.layouts.split(",") if s.strip()}
    cups = {}
    for s in scales:
        for fill in ("empty", "half", "full"):
            b = OBJ.asset_block("paper_cup_d00864" if "paper_cup_d00864" in OBJ.ASSET_FAMILIES else next(k for k, v in OBJ.ASSET_FAMILIES.items() if v[1] == "cup"), fill, s)
            cups[(s, fill)] = b
    rows, t0 = [], time.time()
    for lay in layouts():
        if want and lay["id"] not in want:
            continue
        x, y, facing = lay["pose"]; geo = MT.table_geometry(x, y, facing)
        st = Usd.Stage.CreateInMemory(); UsdGeom.SetStageUpAxis(st, "Z"); UsdGeom.SetStageMetersPerUnit(st, 1.0)
        mp = build_machine(st, "/World/Magnifica", geo["machine"]["pos"][0], geo["machine"]["pos"][1], geo["machine"]["facing"], geo["top"])
        cp = geo["machine"]["features"]["cup_place"]
        allshapes = SH.collision_shapes(st, mp)
        shapes = SH.near(allshapes, cp[:2], 0.08 + a.jitter)
        for s in scales:
            fills = {}
            for fill in ("empty", "half", "full"):
                b = cups[(s, fill)]; obj = SH.object_shapes_from_usd(b["usd"])
                sig = hashlib.sha256(np.round(np.vstack([o.points for o in obj]), 9).tobytes()).hexdigest()[:16]
                fills[fill] = {"collider_points_sha": sig, "usd": b["usd"], "derived_usd_sha256_config": b.get("derived_usd_sha256")}
            obj = SH.object_shapes_from_usd(cups[(s, "empty")]["usd"])
            rng = np.random.default_rng([a.seed, int(s * 100), sum(map(ord, lay['id']))])
            jits = [tuple(v) for v in rng.uniform(-1, 1, (a.random, 2))] if a.random else ((0, 0), (-1, -1), (-1, 1), (1, -1), (1, 1))
            for jx, jy in jits:
                xy = [cp[0] + jx * a.jitter, cp[1] + jy * a.jitter]
                for yaw in [float(v) for v in a.yaws.split(",") if v.strip()]:
                    r = SH.plan_spawn(obj, shapes, xy, float(cp[2]), yaw_deg=yaw, frame_base_z=0.0, clearance=clearance)
                    rows.append({"layout": lay["id"], "side": lay["side"], "pose": lay["pose"], "scale": s, "jitter": [round(float(jx * a.jitter), 6), round(float(jy * a.jitter), 6)],
                                 "yaw_deg": yaw, "cup_place": cp, "fills_collider_identity": fills, **{k: r.get(k) for k in (
                                     "ok", "reason", "legacy_signed_gap_m", "spawn_base_z", "spawn_signed_gap_m", "delta_from_nominal_m",
                                     "active_supports", "support_height_under_footprint", "footprint_points", "footprint_unsupported",
                                     "solver_rest_separation_m", "rest_offset_source", "expected_drop_to_rest_m", "approximate_active_supports",
                                     "active_supports_over_hull_vertex_limit", "object_collider_min_z_local_m", "candidate_supports", "overlapping", "non_support")}})
        print(lay["id"], "done", round(time.time() - t0, 1), "s", flush=True)
    ok = [r for r in rows if r["ok"]]
    def stat(v):
        v = [x for x in v if x is not None]
        return {"n": len(v), "min": round(min(v), 6), "median": round(float(np.median(v)), 6), "max": round(max(v), 6)} if v else None
    summary = {"rows": len(rows), "ok": len(ok), "rejected": {}, "legacy_signed_gap_m": stat([r["legacy_signed_gap_m"] for r in rows]),
               "delta_from_nominal_m": stat([r["delta_from_nominal_m"] for r in ok]),
               "per_scale_legacy_gap_m": {str(s): stat([r["legacy_signed_gap_m"] for r in rows if r["scale"] == s]) for s in scales},
               "per_side_legacy_gap_m": {sd: stat([r["legacy_signed_gap_m"] for r in rows if r["side"] == sd]) for sd in ("left", "right")},
               "active_supports": sorted({n for r in ok for n in (r["active_supports"] or [])}),
               "rest_separation_m": sorted({r["solver_rest_separation_m"] for r in ok})}
    for r in rows:
        if not r["ok"]:
            summary["rejected"][r["reason"]] = summary["rejected"].get(r["reason"], 0) + 1
    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.strip()
    import build_coffee_lab as bcl, coffee_layout as cl
    mfile = bcl._asset_file(cl.load(), "espresso_visual")
    out = {"tool": "tools/datagen/spawn_height_report.py", "repo_head": head, "dirty_tracked": bool(dirty), "clearance_m": clearance,
           "machine_asset": {"file": str(Path(mfile).relative_to(ROOT)), "sha256": sha256(mfile)},
           "physics_backend": "none (pure geometry from composed USD; PhysX not run)",
           "nominal_rule": "legacy spawn: base at features.cup_place z (spec drip-tray height 0.0426 m above the table top)",
           "summary": summary, "rows": rows, "seconds": round(time.time() - t0, 1)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
