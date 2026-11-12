"""Eval-only spout-tip geometry for the coffee station outlet (privileged asset geometry; NEVER a detector input).

Reads the D00154 portafilter mesh with pxr, keeps the vertices within TIP_BAND_MESH of the mesh bottom, splits them into
the two spout tips by the sign of mesh x, and expresses every vertex as a machine-local offset from the station 'spout'
feature (outlet bottom = portafilter bbox centre at z_bottom) using the SAME scale as tools/envs/coffee_station.py
(MESH_SOURCE / MAGNIFICA dims). Output: JSON consumed by tools/perception/outlet_visibility.py.

  python tools/perception/outlet_tip_geometry.py --usd D00154.usd --out docs/assets/perception/outlet_v4/tip_geometry.json
"""
from __future__ import annotations
import argparse, hashlib, json
import numpy as np

OVERALL_LO = np.array([-0.0735, -0.0716, 0.0019]); OVERALL_HI = np.array([0.1002, 0.3434, 0.3059])   # coffee_station.MESH_SOURCE
DIMS = np.array([0.279, 0.389, 0.367])                                                                 # coffee_station.MAGNIFICA dims
TIP_BAND_MESH = 0.010


def tip_offsets(pf_points: np.ndarray, band: float = TIP_BAND_MESH):
    """Machine-local offsets (right_x, back_y, up_z) in metres from the outlet point, per tip ('a': mesh x<0, 'b': x>0)."""
    s = DIMS / (OVERALL_HI - OVERALL_LO)
    P = np.asarray(pf_points, float); zb = P[:, 2].min()
    cx = (P[:, 0].min() + P[:, 0].max()) / 2; cy = (P[:, 1].min() + P[:, 1].max()) / 2
    S = P[P[:, 2] <= zb + band]
    off = np.c_[(S[:, 0] - cx) * s[0], (S[:, 1] - cy) * s[1], (S[:, 2] - zb) * s[2]]
    return {"a": off[S[:, 0] < cx], "b": off[S[:, 0] > cx]}, s


def main():
    from pxr import Usd, UsdGeom
    ap = argparse.ArgumentParser(); ap.add_argument("--usd", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    st = Usd.Stage.Open(a.usd); cache = UsdGeom.XformCache()
    p = st.GetPrimAtPath("/World/part_02/mesh_portafilter")
    pts = np.array(UsdGeom.Mesh(p).GetPointsAttr().Get(), float); M = np.array(cache.GetLocalToWorldTransform(p)).T
    Wp = (M[:3, :3] @ pts.T).T + M[:3, 3]
    tips, s = tip_offsets(Wp)
    out = {"schema": "crossbot-perception/outlet-tip-geometry-v1", "eval_only": True,
           "source": {"usd_sha256": hashlib.sha256(open(a.usd, "rb").read()).hexdigest(), "prim": "/World/part_02/mesh_portafilter",
                      "scale_xyz": s.round(6).tolist(), "band_mesh_m": TIP_BAND_MESH},
           "frame": "machine-local offsets from the station spout feature: x = operator right (= -r in magnifica_features), "
                    "y = into the machine (= -f), z = up",
           "tips": {k: {"n": int(len(v)), "centroid": v.mean(0).round(5).tolist(), "points": v.round(5).tolist()} for k, v in tips.items()}}
    json.dump(out, open(a.out, "w"), indent=1)
    print({k: (v["n"], v["centroid"]) for k, v in out["tips"].items()})


if __name__ == "__main__":
    main()
