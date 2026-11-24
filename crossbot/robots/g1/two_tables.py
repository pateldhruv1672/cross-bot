"""Two-table tray transfer for the Unitree G1 (SIMULATION ONLY): serving table -> dining table at a different height.

* The tray is the plain flat serving tray of the earlier G1 runs: no legs, no handles.
* Both tables are plain rectangular tables: no cut-out, no shelf, no riser.
* The G1's working grasp holds the tray FROM BELOW at its two short ends, and its hand is 41 mm thick there (URDF collision
  points). A flat tray lying fully on a table top leaves no room for that, so the tray rests on a CORNER of each table: one
  corner of the table points at the robot, the tray sits across it, and the tray's two short ends overhang the two table edges.
* Table heights are set for the G1's reach (tray carried at waist height); they are not measured lab furniture.

Everything is seeded and returned as plain JSON-serialisable data so every episode records its own scene.
"""
import dataclasses
import math


def add_args(p):
    p.add_argument("--pick-dz", type=float, default=0.0, help="SERVING table top relative to the proven standing pick height (m)")
    p.add_argument("--place-dz", type=float, default=0.020, help="DINING table top relative to the proven standing pick height (m)")
    p.add_argument("--height-jitter", type=float, default=0.004, help="uniform +- jitter on both table heights (m)")
    p.add_argument("--lat-dist", type=float, default=0.62, help="centre distance serving -> dining tray position (m), sideways")
    p.add_argument("--side", default="left", choices=["left", "right", "auto"], help="dining table on the robot's left / right")
    p.add_argument("--tray-yaw-range", type=float, default=4.0, help="tray yaw on the serving table, uniform +- (deg), independent of the robot")
    p.add_argument("--fill-range", default="0.15,0.90", help="cup fill fraction range (of the usable volume below the headspace)")
    p.add_argument("--max-cup-mass", type=float, default=1.60, help="cap on the total cup + liquid mass (kg); 1.58 kg was the proven payload")
    p.add_argument("--slide", type=float, default=0.0, help="tray STARTS this far (m) further onto the serving table along its diagonal, "
                   "fully on the table (no overhang); the robot slides it out to the corner itself. 0 = old layout (tray across the corner)")
    p.add_argument("--vy-cap", type=float, default=0.10, help="sideways walking speed cap while carrying (m/s)")


def sample_scene(args):
    import numpy as np
    seed = int(args.seed0)
    rng = np.random.default_rng(770000 + seed)
    side = {"left": 1.0, "right": -1.0}.get(args.side)
    if side is None:
        side = 1.0 if int(rng.integers(0, 2)) else -1.0
    j = float(args.height_jitter)
    lo, hi = (float(v) for v in args.fill_range.split(","))
    if not (0.0 <= lo < hi <= 1.0):
        raise ValueError("fill range must be 0 <= lo < hi <= 1")
    scn = {"seed": seed, "side": side,
           "pick_dz_m": float(args.pick_dz + rng.uniform(-j, j)), "place_dz_m": float(args.place_dz + rng.uniform(-j, j)),
           "tray_yaw_deg": float(rng.uniform(-args.tray_yaw_range, args.tray_yaw_range)),
           "tray_xy_jitter_m": [float(rng.uniform(-0.006, 0.006)), float(rng.uniform(-0.008, 0.008))],
           "lat_dist_m": float(args.lat_dist + rng.uniform(-0.02, 0.02)), "dest_x_jitter_m": float(rng.uniform(-0.006, 0.006)),
           "fill_range": [lo, hi], "max_cup_mass_kg": float(args.max_cup_mass), "tray_mass_kg": 0.6,
           # loaded-tray centre of mass: (a) not ahead of the hands' support. The fingertips end 37 mm ahead of the tray centre and the
           # tray creeps ~10-15 mm forward on the hands while walking; pilot p10 (CoM x +21 mm) tipped nose-down and lost the tray.
           # (b) at least ~25 mm inside both table edges of the corner (x - |y| >= corner tip x + margin; tip at -0.06)
           "com_limits": {"min_x_m": -0.025, "max_x_m": 0.007, "max_abs_y_m": 0.03, "max_moment_kg_m": 0.24, "min_x_minus_abs_y_m": -0.025},
           # plain rectangular tables; the corner that points at the robot is at tray-frame x = corner_tip_x_m under the nominal tray
           # position, both edges at 45 deg. edges = [edge that runs toward the other table, other edge] (m)
           "table": {"shape": "plain rectangle, no cut-out; one corner toward the robot", "corner_tip_x_m": -0.06, "top_thick_m": 0.03,
                     "leg_inset_m": 0.13, "serving_edges_m": [0.40, 0.56], "dining_edges_m": [0.70, 0.70]},
           "transfer_back_m": 0.12,
           "provenance": "simulation fixtures sized for the G1 reach; not measured furniture"}
    if float(getattr(args, "slide", 0.0)) > 0.0:
        # user 2026-11-13: the tray must lie fully on the table at the start (no corner exposed) and end at the CENTRE of the dining table.
        # Plain square tables; the tray starts near the middle of the serving table and is slid out to the corner by the robot. The dining
        # table is 0.62 m so the diagonal tray has ~35 mm to every edge at the centre (0.60 m left 25 mm: pilot sl06 ended 22 mm over an edge;
        # at 0.64 m the centre was beyond the reach of the pushing arms from the corner: dev seed 9104 stopped 45 mm short).
        tb = scn["table"]
        tb["serving_edges_m"] = [0.60, 0.60]; tb["dining_edges_m"] = [0.62, 0.62]
        tb["shape"] = "plain squares (serving 0.60 m, dining 0.62 m), no cut-out; the robot works at one corner of each table"
        scn["tray_xy_jitter_m"] = [0.5 * scn["tray_xy_jitter_m"][0], 0.5 * scn["tray_xy_jitter_m"][1]]
        scn["slide_m"] = float(args.slide + rng.uniform(-0.006, 0.006))
        scn["centre_x_m"] = float(tb["corner_tip_x_m"] + tb["dining_edges_m"][0] * math.sqrt(0.5))   # dining-table centre in the corner-pose tray frame
        scn["task_layout"] = ("tray starts fully on the serving table; the robot slides it to the table corner, lifts it there, carries it, "
                              "sets it down across the dining-table corner and pushes it to the centre of the dining table")
    if scn["table"]["serving_edges_m"][0] > scn["lat_dist_m"] * math.sqrt(0.5) - 0.012:
        raise ValueError("tables would overlap")
    return scn


def random_payload(TR, seed, scn):
    """1-4 cups in five tray slots (four corners + centre): mug or espresso cup (at most 2 mugs), random fill; total mass and centre of mass
    are bounded so the tray is stable on the shelf and the wrist load stays near the proven 4-cup payload."""
    import numpy as np
    rng = np.random.default_rng(730000 + int(seed))
    lo, hi = scn["fill_range"]; L = scn["com_limits"]
    slots = [(0.08, 0.10), (-0.08, 0.10), (0.08, -0.10), (-0.08, -0.10), (0.0, 0.0)]      # four corner slots + centre
    for _ in range(2000):
        n = int(rng.integers(1, 5))
        order = rng.permutation(5)[:n]
        kinds = ["mug" if int(rng.integers(0, 2)) else "espresso_cup" for _ in range(n)]
        fills = [float(rng.uniform(lo, hi)) for _ in range(n)]
        jit = [rng.uniform(-0.006, 0.006, 2) for _ in range(n)]
        if kinds.count("mug") > 2:
            continue
        cups, info = [], []
        for slot, kind, f, jj in zip(order, kinds, fills, jit):
            base = TR.MUG if kind == "mug" else TR.ESPRESSO
            bottom = 0.006
            usable = base.height - bottom - base.freeboard            # liquid column of the original "full" cup
            level = bottom + f * usable
            liq_ml = f * base.liquid_ml
            com = (base.mass_cup * 0.45 * base.height + liq_ml * 1e-3 * (bottom + 0.5 * f * usable)) / (base.mass_cup + liq_ml * 1e-3)
            spec = dataclasses.replace(base, liquid_ml=liq_ml, freeboard=base.height - level, com_height=com)
            xy = np.array(slots[int(slot)]) + jj
            cups.append((spec, (float(xy[0]), float(xy[1]))))
            info.append({"kind": kind, "slot": int(slot), "fill_fraction": round(f, 4), "liquid_ml": round(liq_ml, 1),
                         "mass_kg": round(spec.mass, 4), "com_height_m": round(com, 4), "freeboard_m": round(spec.freeboard, 4),
                         "spill_angle_deg": round(math.degrees(spec.spill_angle), 1), "xy_in_tray_m": [round(float(xy[0]), 4), round(float(xy[1]), 4)]})
        m_cups = sum(c.mass for c, _ in cups); m_tot = scn["tray_mass_kg"] + m_cups
        cx = sum(c.mass * xy[0] for c, xy in cups) / m_tot; cy = sum(c.mass * xy[1] for c, xy in cups) / m_tot
        if (m_cups <= scn["max_cup_mass_kg"] and L["min_x_m"] <= cx <= L["max_x_m"] and abs(cy) <= L["max_abs_y_m"]
                and m_tot * (cx + 0.10) <= L["max_moment_kg_m"] and cx - abs(cy) >= L["min_x_minus_abs_y_m"]):
            scn["payload_com_xy_m"] = [round(float(cx), 4), round(float(cy), 4)]
            return cups, info
    raise RuntimeError("no payload sample within the mass / centre-of-mass limits")


def obox(stage, path, size, pos, yaw, color, collide=True):
    """Static box: translate, yaw, scale (in that order) with an optional collider."""
    from pxr import Gf, UsdGeom, UsdPhysics
    c = UsdGeom.Cube.Define(stage, path)
    c.CreateSizeAttr(1.0)
    c.AddTranslateOp().Set(Gf.Vec3d(*[float(v) for v in pos]))
    c.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)))
    c.AddScaleOp().Set(Gf.Vec3f(*[float(v) for v in size]))
    c.CreateDisplayColorAttr([tuple(float(v) for v in color)])
    if collide:
        UsdPhysics.CollisionAPI.Apply(c.GetPrim())
    return c.GetPrim()


def build_table(stage, path, nominal_xy, R, yaw, top_z, scn, color, edges, toward):
    """Plain rectangular table (one slab, four legs, no cut-out). One CORNER points at the robot; the tray rests across it.
    Frame: origin under the nominal tray centre, x away from the robot, y to the robot's left. edges = (length of the edge that
    runs toward the other table, length of the other edge); toward = +1 if the other table is on the robot's left, -1 if right."""
    import numpy as np
    from pxr import UsdGeom
    tb = scn["table"]; th = tb["top_thick_m"]; tip = tb["corner_tip_x_m"]; c = math.sqrt(0.5)
    e_t = np.array([c, toward * c]); e_o = np.array([c, -toward * c]); La, Lb = (float(v) for v in edges)
    UsdGeom.Xform.Define(stage, path)

    def w(v):
        p = R @ np.array([tip + v[0], v[1], 0.0])
        return float(nominal_xy[0] + p[0]), float(nominal_xy[1] + p[1])
    tyaw = yaw + toward * math.pi / 4
    x, y = w(0.5 * La * e_t + 0.5 * Lb * e_o)
    top = obox(stage, path + "/Top", (La, Lb, th), (x, y, top_z - th / 2), tyaw, color)
    lh = top_z - th; ins = tb["leg_inset_m"]; legs = []
    for i, (a_, b_) in enumerate(((ins, ins), (La - 0.06, ins), (ins, Lb - 0.06), (La - 0.06, Lb - 0.06))):
        x, y = w(a_ * e_t + b_ * e_o)
        legs.append(obox(stage, f"{path}/Leg{i}", (0.045, 0.045, lh), (x, y, lh / 2), tyaw, (0.20, 0.20, 0.22)))
    tipw = np.array(w((0.0, 0.0))); ax_t = (R @ np.array([e_t[0], e_t[1], 0.0]))[:2]; ax_o = (R @ np.array([e_o[0], e_o[1], 0.0]))[:2]
    return {"top": top, "legs": legs, "top_z": float(top_z), "tip_xy_world": [round(v, 4) for v in w((0.0, 0.0))],
            "tip_w": tipw, "axis_t_w": ax_t, "axis_o_w": ax_o, "edges": (La, Lb)}


def on_table_margin(T_tray, tab, depth_x, length_y):
    """Smallest distance (m) of the four tray corners INSIDE the table top rectangle (negative = a corner overhangs)."""
    import numpy as np
    m = 1e9
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            c = (T_tray @ np.array([sx * depth_x / 2, sy * length_y / 2, 0.0, 1.0]))[:2] - tab["tip_w"]
            a = float(c @ tab["axis_t_w"]); b = float(c @ tab["axis_o_w"])
            m = min(m, a, b, tab["edges"][0] - a, tab["edges"][1] - b)
    return m


def coffee_surface(stage, cup_path, spec):
    """Visible coffee level (visual only; mass and CoM live on the cup rigid body)."""
    from pxr import Gf, UsdGeom
    c = UsdGeom.Cylinder.Define(stage, cup_path + "/CoffeeSurface")
    c.CreateRadiusAttr(max(0.005, spec.radius - 0.005)); c.CreateHeightAttr(0.0012); c.CreateAxisAttr("Z")
    c.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, float(spec.height - spec.freeboard - spec.height / 2)))
    c.CreateDisplayColorAttr([(0.13, 0.05, 0.02)])
