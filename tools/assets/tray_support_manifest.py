"""Manifest + geometry check for the versioned drip-tray support collider (crossbot.datagen.tray_support).
Pure pxr (no Isaac, no physics). Writes docs/assets/tray_support/flat_v1/{manifest.json,geometry_check.json}.

    python tools/assets/tray_support_manifest.py --out docs/assets/tray_support/flat_v1
"""
import argparse, hashlib, json, os, subprocess, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tools" / "envs"), str(ROOT / "tools" / "datagen")]


def build(mode, pose=None):
    os.environ["CROSSBOT_TRAY_SUPPORT"] = mode
    from pxr import Usd, UsdGeom
    from crossbot.datagen import multitable as MT
    from tools.datagen.spawn_height_report import build_machine
    st = Usd.Stage.CreateInMemory(); UsdGeom.SetStageUpAxis(st, "Z")
    if pose is None:
        import build_coffee_lab as bcl, coffee_station as cs
        mats = {k: bcl._material(st, k, c, 0.4) for k, c in (("silver", (.7, .7, .7)), ("black", (0, 0, 0)), ("darkgrey", (.1, .1, .1)), ("stand", (0, 0, 0)))}
        UsdGeom.Xform.Define(st, "/M"); cs.build_magnifica(st, "/M/asset", mats, articulated=True); return st, "/M/asset", None
    geo = MT.table_geometry(*pose)
    mp = build_machine(st, "/World/Magnifica", geo["machine"]["pos"][0], geo["machine"]["pos"][1], geo["machine"]["facing"], geo["top"])
    return st, mp, geo


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    from pxr import UsdPhysics, UsdShade
    from crossbot.datagen import tray_support as TS, spawn_height as SH, objects as OBJ
    import build_coffee_lab as bcl, coffee_layout as cl
    mfile = Path(bcl._asset_file(cl.load(), "espresso_visual")); adir = mfile.parents[1]
    files = sorted(p for p in adir.rglob("*") if p.is_file())
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    before = sha(mfile)
    st, mp, _ = build("flat_v1")
    body = mp + "/Body"
    # the build already applied flat_v1 through build_magnifica; re-derive the record from the authored prims
    from pxr import Usd
    added = []
    for p in Usd.PrimRange(st.GetPrimAtPath(body + "/" + TS.GROUP)):
        if p.HasAPI(UsdPhysics.CollisionAPI):
            P = np.array(p.GetAttribute("points").Get(), float)
            mat = UsdShade.MaterialBindingAPI(p).GetDirectBinding("physics").GetMaterialPath()
            added.append({"path": str(p.GetPath()).split("/Body/")[-1], "vertices": len(P), "over_physx_hull_vertex_limit_64": len(P) > 64,
                          "bbox_min": np.round(P.min(0), 6).tolist(), "bbox_max": np.round(P.max(0), 6).tolist(),
                          "points_sha": hashlib.sha256(np.round(P, 9).tobytes()).hexdigest()[:16], "physics_material": str(mat).split("/EspressoMesh/")[-1]})
    removed = [str(p.GetPath()).split("/EspressoMesh/")[-1] for p in Usd.PrimRange(st.GetPrimAtPath(body + "/EspressoMesh"))
               if p.HasAPI(UsdPhysics.CollisionAPI) and p.GetAttribute("physics:collisionEnabled").Get() is False]
    # slab numbers from the pure design on a NATIVE build (what the slab is measured from)
    st0, mp0, _ = build("native"); dd = TS.design(st0, mp0 + "/Body")
    mats = {}
    for rel in (TS.PLINTH_MAT, TS.TRAY_MAT):
        pr = st0.GetPrimAtPath(mp0 + "/Body/EspressoMesh/" + rel)
        mats[rel] = {k: (pr.GetAttribute(k).Get() if pr.GetAttribute(k) else None) for k in ("physics:staticFriction", "physics:dynamicFriction", "physics:restitution")}
    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    man = {"version": TS.VERSION, "label": TS.LABEL, "approval": "cross-bot/state/decisionApprovals/2026-11-12-1806 item 1 (Dhruv 18:06 PT)",
           "tool": "tools/assets/tray_support_manifest.py", "repo_head": head, "enable": f"{TS.MODE_ENV}=flat_v1 (default native = pinned colliders)",
           "source_asset": {"file": str(mfile.relative_to(ROOT)), "sha256": before, "sha256_after_build": sha(mfile), "modified": before != sha(mfile),
                            "package_files": len(files), "package_sha256_of_sorted_file_hashes": hashlib.sha256("".join(sha(p) for p in files).encode()).hexdigest()},
           "frame": dd["frame"],
           "slab": {k: v for k, v in dd["slab"].items() if k != "points"}, "tray_recess_xy": dd["tray_xy"],
           "spec_drip_tray_height_m": 0.0426, "slab_top_minus_spec_mm": round((dd["slab"]["top_z"] - 0.0426) * 1000, 4),
           "removed_colliders": removed, "added_colliders": added, "physics_materials": mats,
           "residual_uncertainty": ["PhysX cooks convexHull with hullVertexLimit 64: pieces flagged over_physx_hull_vertex_limit_64 may be simplified (non-load-bearing obstacles/under-slab; verify in simulation)",
                                    "the tray rim colliders stay ~1 mm above the slab top (native); cups whose footprint reaches the rim are not on the flat support",
                                    "no physics run yet: contact/settling validation is preregistered in PREREG.md and queued"]}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(json.dumps(man, indent=1, default=float))
    # geometry check: native vs flat_v1, 3 layouts x 5 scales x centre + 4 jitter corners
    rows = []
    for mode in ("native", "flat_v1"):
        for lid, pose in (("L0", (-0.72, -0.036, 0.0)), ("L1", (-0.683, 0.055, -17.8)), ("R6", (0.665, -0.025, 201.9))):
            st2, mp2, geo = build(mode, pose); cp = geo["machine"]["features"]["cup_place"]
            shapes = SH.near(SH.collision_shapes(st2, mp2), cp[:2], 0.09)
            for s in (0.75, 0.80, 0.85, 0.90, 1.00):
                obj = SH.object_shapes_from_usd(OBJ.asset_block("d00864_cup", "empty", s)["usd"])
                for j in ((0, 0), (1, 1), (-1, 1), (1, -1), (-1, -1)):
                    r = SH.plan_spawn(obj, shapes, [cp[0] + 0.008 * j[0], cp[1] + 0.008 * j[1]], float(cp[2]))
                    rows.append({"mode": mode, "layout": lid, "scale": s, "jitter_m": [0.008 * j[0], 0.008 * j[1]], "ok": r.get("ok"), "reason": r.get("reason"),
                                 "surface": (r.get("support_surface") or {}).get("class"), "incline_deg": (r.get("support_surface") or {}).get("incline_deg"),
                                 "legacy_signed_gap_mm": None if r.get("legacy_signed_gap_m") is None else round(r["legacy_signed_gap_m"] * 1000, 3),
                                 "active_supports": [x.split("/")[-1] for x in r.get("active_supports") or []],
                                 "overlapping": [x.split("/")[-1] for x in r.get("overlapping") or []]})
    import collections
    summ = {m: dict(collections.Counter(f"{r['scale']}|{'ok' if r['ok'] else r['reason']}|{r['surface']}" for r in rows if r["mode"] == m)) for m in ("native", "flat_v1")}
    nominal = [r for r in rows if r["jitter_m"] == [0, 0]]
    (out / "geometry_check.json").write_text(json.dumps({"tool": "tools/assets/tray_support_manifest.py", "repo_head": head, "physics": "none (geometry only)",
        "summary": summ, "nominal_xy": nominal, "rows": rows}, indent=1, default=float))
    print(json.dumps(summ, indent=1)); print("removed", removed); print("asset modified", man["source_asset"]["modified"])


if __name__ == "__main__":
    main()
