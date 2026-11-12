"""Build the datacenter pack's USD stage from envs/datacenter/layout.yaml (usd-core or Isaac Sim python; no Kit needed).

  python envs/datacenter/tools/build_scene.py [--out usd/datacenter.usda] [--vertiv path/to/VR3307_main.usd]

Authored physics (UsdPhysics, PhysX schema attributes where needed):
  * every modelled 1U server is a rigid body on a PrismaticJoint along the rack depth axis (rails), limits
    [0, rail_travel_m], rail drag as a linear joint drive (stiffness 0, damping) - viscous, no Coulomb breakaway;
  * the server named by --detailed (default srv_b3_u20, the scenario's faulty unit) carries a motherboard with DIMM
    sockets: socket walls (colliders), two spring-loaded latches per socket (RevoluteJoint + angular drive to closed,
    limit [0, latch_open_deg]) whose hooks overlap the module's top corners, and the modules as free rigid bodies;
  * the hall door is a leaf on a RevoluteJoint (no closer: hold-open door);
  * racks, walls, bench and obstacles are static colliders. With --vertiv, each rack also references the NVIDIA
    SimReady Vertiv VR3307 package as visual-only geometry (CC-BY-4.0, not in git: envs/datacenter/ASSETS.md).
The xArm station is NOT copied: Isaac runs build the repo station with scene.py at the bench pose (see README).
"""
from __future__ import annotations
import argparse, math, sys
from pathlib import Path

import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

HERE = Path(__file__).resolve().parents[1]


def _mat(stage, path, rgb, rough=0.6):
    m = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, path + "/S")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(rough)
    m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return m


def box(stage, path, centre, size, mat=None, collide=True, rot_z=0.0):
    c = UsdGeom.Cube.Define(stage, path)
    c.CreateSizeAttr(1.0)
    xf = UsdGeom.Xformable(c)
    xf.AddTranslateOp().Set(Gf.Vec3d(*centre))
    if rot_z:
        xf.AddRotateZOp().Set(float(rot_z))
    xf.AddScaleOp().Set(Gf.Vec3f(*size))
    if collide:
        UsdPhysics.CollisionAPI.Apply(c.GetPrim())
    if mat is not None:
        UsdShade.MaterialBindingAPI.Apply(c.GetPrim()).Bind(mat)
    return c


def small_contact(prim, offset=0.0005):
    prim.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(offset)
    prim.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0.0)


def rigid(stage, path, centre, mass, rot_z=0.0):
    x = UsdGeom.Xform.Define(stage, path)
    xf = UsdGeom.Xformable(x)
    xf.AddTranslateOp().Set(Gf.Vec3d(*centre))
    if rot_z:
        xf.AddRotateZOp().Set(float(rot_z))
    UsdPhysics.RigidBodyAPI.Apply(x.GetPrim())
    UsdPhysics.MassAPI.Apply(x.GetPrim()).CreateMassAttr(float(mass))
    return x


def joint_frames(j, body0_pos, body1_pos, anchor, rot0=Gf.Quatf(1, 0, 0, 0), rot1=Gf.Quatf(1, 0, 0, 0)):
    a = Gf.Vec3f(*anchor)
    j.CreateLocalPos0Attr().Set(a - Gf.Vec3f(*body0_pos) if body0_pos is not None else a)
    j.CreateLocalPos1Attr().Set(a - Gf.Vec3f(*body1_pos))
    j.CreateLocalRot0Attr().Set(rot0)
    j.CreateLocalRot1Attr().Set(rot1)


def dimm_socket(stage, root, origin, L, mats, latch_open_deg, module_id, latch_k=1.0):
    """Socket at origin (floor centre), module axis along world x. Returns prim paths. Static socket, latches on
    revolute joints to `root`'s parent body (None = world), module free."""
    Lm, T, H = L["dimm"]["size"]
    ox, oy, oz = origin
    # socket floor + walls (static colliders, part of the motherboard)
    box(stage, f"{root}/floor", (ox, oy, oz - 0.002), (Lm, 0.012, 0.004), mats["pcb"])          # ends free for the latches
    for s, name in ((1, "wall_n"), (-1, "wall_s")):
        w = box(stage, f"{root}/{name}", (ox, oy + s * (T / 2 + 0.0005 + 0.0015), oz + 0.004), (Lm - 0.004, 0.003, 0.008), mats["socket"])
        small_contact(w.GetPrim())
    # module
    mpath = f"{root}/{module_id}"
    mz = oz + H / 2 + 0.0005
    rigid(stage, mpath, (ox, oy, mz), L["dimm"]["mass_kg"])
    g = box(stage, f"{mpath}/pcb", (0, 0, 0), (Lm, T, H), mats["dimm"])
    small_contact(g.GetPrim())
    stage.GetPrimAtPath(mpath).CreateAttribute("physxRigidBody:solverPositionIterationCount", Sdf.ValueTypeNames.UInt).Set(32)
    # latches: pivot at floor level just beyond each module end; hook overlaps the module's top corner by 3 mm
    latches = []
    for s, name in ((1, "latch_pos"), (-1, "latch_neg")):
        px = ox + s * (Lm / 2 + 0.004)
        lp = f"{root}/{name}"
        rigid(stage, lp, (px, oy, oz), 0.005)
        arm = box(stage, f"{lp}/arm", (0, 0, 0.002 + (H + 0.004) / 2), (0.003, 0.008, H + 0.004), mats["latch"])   # starts 2 mm above the pivot
        # hook underside 1 mm above the module's top edge (module top = H + 0.5 mm above the socket floor)
        hook = box(stage, f"{lp}/hook", (-s * 0.0045, 0, H + 0.0015 + 0.002), (0.005, 0.008, 0.004), mats["latch"])
        for p in (arm, hook):
            small_contact(p.GetPrim())
        j = UsdPhysics.RevoluteJoint.Define(stage, f"{lp}/hinge")
        j.CreateBody1Rel().SetTargets([lp])
        j.CreateAxisAttr("Y")
        joint_frames(j, None, (px, oy, oz), (px, oy, oz))
        lo, hi = (0.0, latch_open_deg) if s > 0 else (-latch_open_deg, 0.0)
        j.CreateLowerLimitAttr(lo); j.CreateUpperLimitAttr(hi)
        d = UsdPhysics.DriveAPI.Apply(j.GetPrim(), "angular")
        d.CreateTypeAttr("force"); d.CreateStiffnessAttr(latch_k); d.CreateDampingAttr(0.01); d.CreateTargetPositionAttr(0.0)   # detent spring, N m/deg
        latches.append({"path": lp, "joint": f"{lp}/hinge", "open_sign": s})
    return {"module": mpath, "latches": latches, "module_z0": mz}


def server(stage, path, slot_front, facing_sign, L, mats, detailed=False, rail_damping=40.0):
    """Rigid 1U chassis on a prismatic joint to the world along +-y (rack depth). slot_front = front-face centre."""
    S = L["server"]
    w, h, d = S["size"]
    cy = slot_front[1] - facing_sign * d / 2           # chassis centre behind the front face
    c = (slot_front[0], cy, slot_front[2])
    rigid(stage, path, c, S["mass_kg"])
    box(stage, f"{path}/chassis", (0, 0, 0), (w, d, h), mats["chassis"])
    box(stage, f"{path}/bezel", (0, facing_sign * (d / 2 - 0.004), 0), (w, 0.008, h), mats["bezel"], collide=False)
    for s in (1, -1):                                    # front handles (rack ears)
        box(stage, f"{path}/handle_{'l' if s > 0 else 'r'}", (s * (w / 2 - 0.02), facing_sign * (d / 2 + 0.015), 0), (0.015, 0.03, 0.03), mats["handle"])
    led = box(stage, f"{path}/status_led", (w / 2 - 0.05, facing_sign * (d / 2 + 0.0005), 0.01), (0.008, 0.002, 0.004), mats["led_ok"], collide=False)
    led.GetPrim().CreateAttribute("crossbot:indicator", Sdf.ValueTypeNames.String).Set("status")
    j = UsdPhysics.PrismaticJoint.Define(stage, f"{path}/rails")
    j.CreateBody1Rel().SetTargets([path])
    j.CreateAxisAttr("Y")
    joint_frames(j, None, c, c)
    tr = S["rail_travel_m"]
    lo, hi = (0.0, tr) if facing_sign > 0 else (-tr, 0.0)
    j.CreateLowerLimitAttr(lo); j.CreateUpperLimitAttr(hi)
    dr = UsdPhysics.DriveAPI.Apply(j.GetPrim(), "linear")
    dr.CreateTypeAttr("force"); dr.CreateStiffnessAttr(0.0); dr.CreateDampingAttr(rail_damping)
    stage.GetPrimAtPath(path).CreateAttribute("crossbot:pull_axis", Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(0, facing_sign, 0))
    return {"path": path, "joint": f"{path}/rails", "centre": c, "pull_dir": (0, facing_sign, 0)}


def materials(stage):
    return {k: _mat(stage, f"/World/Looks/{k}", rgb) for k, rgb in {
        "floor": (0.35, 0.36, 0.38), "wall": (0.85, 0.85, 0.83), "rack": (0.10, 0.10, 0.11), "chassis": (0.55, 0.56, 0.58),
        "bezel": (0.08, 0.08, 0.09), "handle": (0.75, 0.75, 0.76), "led_ok": (0.1, 0.9, 0.2), "led_fault": (1.0, 0.55, 0.0),
        "bench": (0.80, 0.68, 0.50), "pcb": (0.05, 0.35, 0.15), "socket": (0.12, 0.12, 0.12), "latch": (0.9, 0.9, 0.9),
        "dimm": (0.1, 0.45, 0.2), "door": (0.55, 0.42, 0.28), "crac": (0.8, 0.8, 0.82)}.items()}


def build(out: Path, vertiv: str = None, detailed: str = "srv_b3_u20", fault: str = "srv_b3_u20"):
    L = yaml.safe_load(open(HERE / "layout.yaml"))
    stage = Usd.Stage.CreateNew(str(out)) if not out.exists() else Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z); UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, "/World"); stage.SetDefaultPrim(world.GetPrim())
    sc = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    sc.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1)); sc.CreateGravityMagnitudeAttr(9.81)
    M = materials(stage)
    # floor, walls (door gap), ceiling-less
    xs = [r["rect"] for r in L["rooms"].values()]
    x0, y0, x1, y1 = min(r[0] for r in xs), min(r[1] for r in xs), max(r[2] for r in xs), max(r[3] for r in xs)
    box(stage, "/World/Room/floor", ((x0 + x1) / 2, (y0 + y1) / 2, -0.05), (x1 - x0 + 1, y1 - y0 + 1, 0.1), M["floor"])
    t, hgt = L["wall_thickness"], L["wall_height"]
    for i, (a, b, c, d) in enumerate([(x0 - t, y0 - t, x1 + t, y0), (x0 - t, y1, x1 + t, y1 + t), (x0 - t, y0, x0, y1), (x1, y0, x1 + t, y1)]):
        box(stage, f"/World/Room/wall_{i}", ((a + c) / 2, (b + d) / 2, hgt / 2), (c - a, d - b, hgt), M["wall"])
    dr = L["door"]; wx = dr["wall_x"]; dy0, dy1 = dr["centre_y"] - dr["width"] / 2, dr["centre_y"] + dr["width"] / 2
    box(stage, "/World/Room/partition_s", (wx, (y0 + dy0) / 2, hgt / 2), (t, dy0 - y0, hgt), M["wall"])
    box(stage, "/World/Room/partition_n", (wx, (dy1 + y1) / 2, hgt / 2), (t, y1 - dy1, hgt), M["wall"])
    box(stage, "/World/Room/partition_head", (wx, dr["centre_y"], (dr["height"] + hgt) / 2), (t, dr["width"], hgt - dr["height"]), M["wall"])
    # door leaf on a revolute joint (hinge at the south jamb), swings into the hall
    hinge = (wx, dy0, 0.0)
    leaf_c = (wx + 0.03, dr["centre_y"], dr["height"] / 2)
    rigid(stage, f"/World/Doors/{dr['id']}", leaf_c, 30.0)
    box(stage, f"/World/Doors/{dr['id']}/leaf", (0, 0, 0), (0.045, dr["width"] - 0.01, dr["height"] - 0.01), M["door"])
    j = UsdPhysics.RevoluteJoint.Define(stage, f"/World/Doors/{dr['id']}/hinge")
    j.CreateBody1Rel().SetTargets([f"/World/Doors/{dr['id']}"]); j.CreateAxisAttr("Z")
    joint_frames(j, None, leaf_c, (hinge[0] + 0.03, hinge[1], leaf_c[2]))
    j.CreateLowerLimitAttr(-100.0); j.CreateUpperLimitAttr(0.0)
    # racks + servers
    R, S = L["racks"], L["server"]
    info = {"servers": {}}
    for row in R["rows"]:
        sgn = 1 if row["facing"] == "north" else -1
        for i in range(row["count"]):
            rid = f"rack_{row['id']}{i + 1}"; x = row["x0"] + i * R["pitch_x"]
            rp = f"/World/Racks/{rid}"
            UsdGeom.Xform.Define(stage, rp)
            W_, D_, H_ = R["size"]
            # frame: 4 posts + side panels + top/bottom (static colliders); interior left open for the chassis
            for sx in (1, -1):
                box(stage, f"{rp}/side_{'e' if sx > 0 else 'w'}", (x + sx * (W_ / 2 - 0.01), row["centre_y"], H_ / 2), (0.02, D_, H_), M["rack"])
            box(stage, f"{rp}/top", (x, row["centre_y"], H_ - 0.01), (W_, D_, 0.02), M["rack"])
            box(stage, f"{rp}/base", (x, row["centre_y"], 0.04), (W_, D_, 0.08), M["rack"])
            box(stage, f"{rp}/rear", (x, row["centre_y"] - sgn * (D_ / 2 - 0.01), H_ / 2), (W_, 0.02, H_), M["rack"])
            if vertiv:
                v = stage.DefinePrim(f"{rp}/vertiv_vr3307", "Xform")
                v.GetReferences().AddReference(vertiv)
                xf = UsdGeom.Xformable(v); xf.AddTranslateOp().Set(Gf.Vec3d(x, row["centre_y"], 0.0)); xf.AddRotateZOp().Set(90.0 if sgn > 0 else -90.0)
                v.CreateAttribute("crossbot:visual_only", Sdf.ValueTypeNames.Bool).Set(True)
            fy = row["centre_y"] + sgn * D_ / 2
            for u in R["servers_at_u"]:
                z = R["u1_bottom_z"] + (u - 1) * R["u_height"] + S["size"][1] / 2
                sid = f"srv_{row['id']}{i + 1}_u{u}"
                srv = server(stage, f"{rp}/{sid}", (x, fy - sgn * 0.02, z), sgn, L, M)
                if sid == fault:
                    UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(f"{srv['path']}/status_led")).Bind(M["led_fault"])
                if sid == detailed:
                    # motherboard + sockets + modules as chassis-local geometry (they ride with the chassis). The
                    # articulated socket (latch joints, free module) is exercised on its own stage by physics_check.py.
                    Lm, T, Hd = L["dimm"]["size"]
                    box(stage, f"{srv['path']}/board", (0, 0, -S["size"][1] / 2 + 0.004), (0.40, 0.45, 0.002), M["pcb"], collide=False)
                    for k, sl in enumerate(S["dimm_slots"]):
                        yy = (k - 0.5) * 0.03
                        box(stage, f"{srv['path']}/socket_{sl}", (0, yy, -S["size"][1] / 2 + 0.008), (Lm + 0.01, 0.008, 0.006), M["socket"], collide=False)
                        box(stage, f"{srv['path']}/dimm_{sl}", (0, yy, -S["size"][1] / 2 + 0.008 + min(Hd, S['size'][1] - 0.012) / 2), (Lm, T, min(Hd, S['size'][1] - 0.012)), M["dimm"], collide=False)
                    srv["sockets"] = list(S["dimm_slots"])
                info["servers"][sid] = srv
    # bench
    b = L["bench"]
    box(stage, "/World/Workshop/bench_top", (b["pos"][0], b["pos"][1], b["top_height"] - 0.02), (b["size"][0], b["size"][1], 0.04), M["bench"])
    for sx in (1, -1):
        for sy in (1, -1):
            box(stage, f"/World/Workshop/bench_leg_{'e' if sx > 0 else 'w'}{'n' if sy > 0 else 's'}", (b["pos"][0] + sx * (b["size"][0] / 2 - 0.05), b["pos"][1] + sy * (b["size"][1] / 2 - 0.05), (b["top_height"] - 0.04) / 2), (0.05, 0.05, b["top_height"] - 0.04), M["rack"])
    st = stage.DefinePrim("/World/Workshop/xarm_station", "Xform")
    st.CreateAttribute("crossbot:build", Sdf.ValueTypeNames.String).Set("scene.build(stage) at bench pose (repo scene.py); not copied")
    UsdGeom.Xformable(st).AddTranslateOp().Set(Gf.Vec3d(b["pos"][0], b["pos"][1], b["top_height"]))
    for o in L["obstacles"]:
        r = o["rect"]
        box(stage, f"/World/Hall/{o['id']}", ((r[0] + r[2]) / 2, (r[1] + r[3]) / 2, o["height"] / 2), (r[2] - r[0], r[3] - r[1], o["height"]), M["crac"])
    stage.GetRootLayer().customLayerData = {"crossbot:source": "envs/datacenter/layout.yaml", "crossbot:generator": "envs/datacenter/tools/build_scene.py"}
    if stage.GetRootLayer().identifier.startswith("anon:"):
        stage.GetRootLayer().Export(str(out))
    else:
        stage.GetRootLayer().Save()
    return stage, info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "usd" / "datacenter.usda"))
    ap.add_argument("--vertiv", default=None, help="path/URL of VR3307_main.usd (visual only)")
    a = ap.parse_args()
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()
    st, info = build(out, a.vertiv)
    n = sum(1 for _ in st.Traverse())
    print(f"{out}: {n} prims, {len(info['servers'])} servers on rails, detailed sockets: "
          f"{[s for s, v in info['servers'].items() if v.get('sockets')]}")
