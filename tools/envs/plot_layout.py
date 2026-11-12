"""Top-down layout figure of the coffee lab (docs/COFFEE_LAB.md), drawn from layout.yaml.

    python tools/envs/plot_layout.py [--out envs/coffee_lab/maps/coffee_lab_layout.png]     (needs matplotlib)
"""
import argparse, math, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import coffee_layout as cl   # noqa: E402
import export_maps as em     # noqa: E402


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Arc, Polygon, Rectangle
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(cl.ENV_DIR / "maps" / "coffee_lab_layout.png"))
    a = ap.parse_args()
    lay = cl.load()
    W, L = lay["room"]["size"]
    grid, origin, res = em.rasterize(lay)
    fig, ax = plt.subplots(figsize=(7.2, 12.6), dpi=140)
    ext = (origin[0], origin[0] + grid.shape[1] * res, origin[1], origin[1] + grid.shape[0] * res)
    show = np.where(grid == em.OCC, 0.80, np.where(grid == em.FREE, 1.0, 0.93))
    ax.imshow(show, origin="lower", extent=ext, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    for w in cl.wall_boxes(lay):
        cx, cy, cz, sx, sy, sz = w["box"]
        if cz - sz / 2 < 0.01:
            ax.add_patch(Rectangle((cx - sx / 2, cy - sy / 2), sx, sy, color="#27272a"))
    groups = {"seat": "#c2410c", "delivery_table": "#a1a1aa", "counter": "#78716c", "coffee_machine": "#0f766e", "tray": "#b45309", "cup": "#be123c"}
    for p in cl.all_props(lay):
        asst = lay["assets"][p["asset"]]
        poly = cl.footprint_corners(p["pos"], asst["dims"], p["asset_yaw"])
        ax.add_patch(Polygon(poly, closed=True, fc=groups.get(p.get("semantic"), "#d4d4d8"), ec="#3f3f46", lw=0.5, alpha=0.85))
    ft = cl.station_table_footprint(lay)
    ax.add_patch(Polygon(cl.footprint_corners(ft["centre"], ft["dims"], ft["yaw"]), closed=True, fc="none", ec="#0f766e", lw=1.4))
    setup = cl.station_setup(lay); sp, syaw = cl.station_pose(lay)
    for side, arm in setup["arms"].items():
        b = sp + cl.yaw_rot(syaw) @ np.array(arm["base_xy"])
        ax.plot(*b, "o", ms=7, mfc="white", mec="#0f766e", mew=1.6)
    ax.text(sp[0], sp[1] - 0.05, "xArm-7 bimanual\ncoffee station", ha="center", va="center", fontsize=7, color="#0f766e")
    for d in lay["doors"]:
        g = cl.door_geometry(lay, d)
        h = g["hinge"]
        a0 = math.degrees(math.atan2(g["latch_dir"][1], g["latch_dir"][0]))
        a1 = a0 + (g["open_sign"] or 1) * d["max_open_deg"]
        col = "#dc2626" if d["locked"] else "#16a34a"
        ax.add_patch(Arc(h, 2 * d["width"], 2 * d["width"], theta1=min(a0, a1), theta2=max(a0, a1), color=col, lw=1.0, ls="--"))
        ax.plot([h[0], h[0] + g["latch_dir"][0] * d["width"]], [h[1], h[1] + g["latch_dir"][1] * d["width"]], color=col, lw=2.5)
        txt = f"{d['id']}\n{'LOCKED' if d['locked'] else 'open'}, push from {g['push_from']}"
        tp = g["centre"] + g["normal_in"] * 0.45
        ax.text(tp[0], tp[1], txt, fontsize=6.2, ha="center", va="center", color=col)
    for pp in lay["people"]:
        if pp.get("seat"):
            s = next(p for p in cl.all_props(lay) if p["id"] == pp["seat"]); xy = s["pos"][:2]
        else:
            xy = pp["pos"]
        ax.plot(*xy, "o", ms=9, mfc="#7c3aed", mec="white")
    for d in lay["docks"]:
        poly = cl.footprint_corners(d["pos"], d["size"], d["facing"])
        ax.add_patch(Polygon(poly, closed=True, fc=d["color"], alpha=0.55, ec="none"))
        ax.text(d["pos"][0], d["pos"][1], d["robot"].upper(), ha="center", va="center", fontsize=7, weight="bold")
    for dv in lay["deliveries"]:
        x, y, yaw = dv["robot_pose"]
        ax.annotate("", xy=(x + 0.3 * math.cos(math.radians(yaw)), y + 0.3 * math.sin(math.radians(yaw))), xytext=(x, y),
                    arrowprops=dict(arrowstyle="->", color="#2563eb", lw=1.2))
    pick = lay["xarm_station"]["serving"]["tray_pickup_robot_pose"]
    ax.annotate("", xy=(pick[0], pick[1] + 0.3), xytext=(pick[0], pick[1]), arrowprops=dict(arrowstyle="->", color="#2563eb", lw=1.6))
    ax.text(pick[0] + 0.12, pick[1] - 0.1, "tray pickup", fontsize=6.5, color="#2563eb")
    for name, (x0, y0, x1, y1) in lay["regions"].items():
        ax.text(x0 + 0.08, y1 - 0.15, name.replace("_", " "), fontsize=6.5, color="#52525b", style="italic", va="top")
    ax.set_xlim(origin[0], W + 0.6); ax.set_ylim(origin[1], L + 0.5)
    ax.set_aspect("equal"); ax.set_xlabel("x (m), east"); ax.set_ylabel("y (m), north")
    ax.set_title("Coffee-service lab, 22 x 42 ft (6.71 x 12.80 m), placeholder layout\nNav2 map 0.05 m: grey = occupied; purple = guests; arrows = G1 delivery poses", fontsize=8.5)
    fig.tight_layout(); fig.savefig(a.out); print(a.out)


if __name__ == "__main__":
    main()
