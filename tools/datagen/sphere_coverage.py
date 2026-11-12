"""Per-link sphere coverage of the fitted cuRobo model (link frames, no FK): fraction of mesh surface samples inside the
union of that link's spheres (and within 3 mm of it), plus a grid figure of mesh points (grey) and spheres (orange)."""
import json, sys
from pathlib import Path
import numpy as np, yaml, trimesh, xml.etree.ElementTree as ET
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[2]; OUT = ROOT / "runs/curobo_check"
cfg = yaml.safe_load(open(ROOT / "configs/curobo/xarm7_gripper.yml"))["kinematics"]
urdf = ET.parse(cfg["urdf_path"]).getroot()
rep = {}; links = [l for l in cfg["collision_link_names"]]
fig = plt.figure(figsize=(20, 12))
for k, ln in enumerate(links):
    el = urdf.find(f"link[@name='{ln}']/collision")
    raw = cfg["collision_spheres"].get(ln, []) or []
    S = np.array([list(sp["center"]) + [sp["radius"]] if isinstance(sp, dict) else sp for sp in raw], float).reshape(-1, 4)
    if el is None:
        rep[ln] = {"mesh": None, "spheres": len(S)}; continue
    g = el.find("geometry/mesh"); o = el.find("origin")
    m = trimesh.load(str(Path(cfg["asset_root_path"]) / g.get("filename").replace("package://", "")), force="mesh")
    if o is not None and o.get("xyz"):
        m.apply_translation([float(v) for v in o.get("xyz").split()])
    P, _ = trimesh.sample.sample_surface(m, 4000, seed=0)
    if len(S):
        d = np.linalg.norm(P[:, None, :] - S[None, :, :3], axis=2) - S[None, :, 3]
        dm = d.min(1)
    else:
        dm = np.full(len(P), np.inf)
    rep[ln] = {"spheres": int(len(S)), "inside": float((dm <= 0).mean()), "within_3mm": float((dm <= 0.003).mean()), "worst_gap_mm": float(1000 * dm.max())}
    ax = fig.add_subplot(3, 5, k + 1, projection="3d")
    sel = P[::4]; ax.scatter(sel[:, 0], sel[:, 1], sel[:, 2], s=0.4, c=np.where(dm[::4] <= 0.003, "0.55", "red"))
    u, w = np.mgrid[0:2 * np.pi:12j, 0:np.pi:7j]
    for x, y, z, r in S:
        ax.plot_wireframe(x + r * np.cos(u) * np.sin(w), y + r * np.sin(u) * np.sin(w), z + r * np.cos(w), color="tab:orange", linewidth=0.3)
    c = P.mean(0); e = max(np.ptp(P, 0).max() / 2, 0.02) * 1.1
    ax.set_xlim(c[0] - e, c[0] + e); ax.set_ylim(c[1] - e, c[1] + e); ax.set_zlim(c[2] - e, c[2] + e); ax.set_box_aspect((1, 1, 1))
    ax.set_title(f"{ln}: {len(S)} sph, {100*rep[ln]['within_3mm']:.0f}% <=3mm", fontsize=9); ax.tick_params(labelsize=5)
fig.suptitle("cuRobo xArm-7 + gripper collision spheres (orange) vs collision-mesh surface samples (grey covered within 3 mm, red uncovered)")
fig.tight_layout(); fig.savefig(OUT / "spheres_per_link.png", dpi=90)
(OUT / "coverage.json").write_text(json.dumps(rep, indent=1)); print(json.dumps(rep))
