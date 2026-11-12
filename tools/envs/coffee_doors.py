"""Door construction for the coffee lab: single hinged doors and the badge-access double door.

Every door is one fixed-base PhysX articulation: a Frame link (jambs + head) fixed to the world and one hinged Panel
per leaf. A badge door additionally has, on its active leaf:
  LeverIn / LeverOut  revolute links (axis normal to the leaf), spring-returned, 0..-45 deg (handle end down)
  Bolt                prismatic link at the meeting edge, 0 (thrown) .. -0.022 m (retracted), spring drive
  CardReader          on the corridor face above the lever, with red/green LEDs
and the inactive leaf (bolted, hinge limits [0, 0]) carries a notch with a strike lip on its room side. While the bolt
is thrown it physically catches the lip, so the active leaf cannot swing. Retracting it is the job of the lockset
logic in coffee_door_runtime.py (inside lever: always; outside lever: only for unlock_seconds after a badge read).
Leaf frame: x from the hinge towards the meeting edge, y = z x latch, depth d in [0, panel_thickness] measured from
the face the door swings towards (y = -open_sign * d).
"""
import math

import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdPhysics

import coffee_layout as cl

GAP = 0.003           # clearance at each leaf edge
LEVER_Z = 1.00        # lever spindle height (photo: ~1.0 m)
# Commercial mortise lever trim, typical dimensions (ESTIMATES, not measured on the lab door): lever length 120 mm from
# the spindle, grip diameter 19 mm, rose diameter 68 mm, grip centreline 60 mm off the face, 45 deg to retract the latch;
# ADA 404.2.7 / ANSI A156: operable with <= 22 N (5 lbf) and no tight grasping or twisting.
LEVER = {"length": 0.120, "grip_d": 0.019, "rose_d": 0.068, "offset": 0.060, "travel_deg": 45.0, "stiffness_nm_per_deg": 0.033}
READER_Z = 1.18       # card reader centre: 18 cm above the lever (photo: 15-20 cm)
CYLINDER_Z = 1.085    # key cylinder between lever and reader
NOTCH = {"x": 0.016, "z": (0.970, 1.030), "lip_depth": 0.008}   # bolt (14.5-30.5 mm deep) clears the lip below ~0.4 deg
BOLT = {"back": 0.012, "throw": 0.016, "travel": 0.022, "depth": (0.0145, 0.0305), "height": 0.03}


def _b():
    import build_coffee_lab as b
    return b


def _leaf_boxes(lw, h, pt, window=None, notch=None):
    """Boxes (cx, cd, cz, sx, sd, sz) in leaf coordinates (x along, d depth from the swing-side face) for a slab with an
    optional window cut-out (x0, x1, z0, z1) and an optional notch at the meeting edge (z band, full depth)."""
    x0, x1 = GAP, lw - GAP
    zb, zt = 0.012, h - 0.004
    bands = []   # (z0, z1, x-ranges)
    cuts = []
    if notch:
        cuts.append((notch["z"][0], notch["z"][1], [(x0, x1 - notch["x"])]))
    if window:
        wx0, wx1, wz0, wz1 = window
        cuts.append((wz0, wz1, [(x0, wx0), (wx1, x1)]))
    cuts.sort()
    z = zb
    for c0, c1, xr in cuts:
        if c0 > z:
            bands.append((z, c0, [(x0, x1)]))
        bands.append((c0, c1, xr))
        z = c1
    if zt > z:
        bands.append((z, zt, [(x0, x1)]))
    out = []
    for z0, z1, xr in bands:
        for a, bx in xr:
            out.append(((a + bx) / 2, pt / 2, (z0 + z1) / 2, bx - a, pt, z1 - z0))
    return out


def _put(stage, path, s, cx, cd, cz, sx, sd, sz, mat, collide=True):
    """Place a leaf-coordinate box (depth d -> y = -s * d) under a leaf-local prim."""
    return _b()._box(stage, path, (cx, -s * cd, cz), (sx, sd, sz), mat, collide=collide)


def build_door(stage, lay, d, mats):
    b = _b()
    dp = lay["door_physics"]
    g = cl.door_geometry(lay, d)
    t = lay["room"]["wall_thickness"]
    h, pt, fw = d["height"], dp["panel_thickness"], dp["frame_width"]
    root = f"/World/Doors/{d['id']}"
    door = UsdGeom.Xform.Define(stage, root)
    acc = d.get("access") or {}
    b._tag(door.GetPrim(), d["id"], "door", locked=bool(d["locked"]), push_from=g["push_from"], pull_from=g["pull_from"],
           opens="in" if d["swing"] == "in" else "out", label=d.get("label", d["id"]), leaves=len(g["leaves"]),
           access_outside=acc.get("outside", "free"), access_inside=acc.get("inside", "free"))
    UsdPhysics.ArticulationRootAPI.Apply(door.GetPrim())
    door.GetPrim().CreateAttribute("physxArticulation:enabledSelfCollisions", Sdf.ValueTypeNames.Bool).Set(True)
    # Frame link in world coordinates (identity transform), jambs at the two outer ends, head across the opening.
    frame = UsdGeom.Xform.Define(stage, root + "/Frame")
    UsdPhysics.RigidBodyAPI.Apply(frame.GetPrim())
    UsdPhysics.MassAPI.Apply(frame.GetPrim()).CreateMassAttr(15.0)
    a, n, c = g["along"], g["normal_in"], g["centre"]
    W = g["width"]
    mid = c - n * t / 2
    fmat = mats["frame_white"] if d.get("style") == "maple_vision" else mats["frame"]
    for k, side in enumerate((-1, 1)):
        p = mid + a * side * (W / 2 + fw / 2)
        b._box(stage, f"{root}/Frame/jamb_{k}", (p[0], p[1], (h + fw) / 2), (abs(a[0]) * fw + abs(n[0]) * t, abs(a[1]) * fw + abs(n[1]) * t, h + fw), fmat)
    b._box(stage, f"{root}/Frame/head", (mid[0], mid[1], h + fw / 2), (abs(a[0]) * (W + 2 * fw) + abs(n[0]) * t, abs(a[1]) * (W + 2 * fw) + abs(n[1]) * t, fw), fmat)
    if d.get("style") == "maple_vision" and d.get("sign_right_of_frame", True):
        # room sign on the corridor wall, right of the frame as seen from the corridor (looking along +normal_in)
        right = np.array([n[1], -n[0]])
        sp = c + right * (W / 2 + fw + 0.22) - n * (t + 0.004)
        b._box(stage, f"{root}/room_sign", (sp[0], sp[1], 1.52), (abs(a[0]) * 0.20 + abs(n[0]) * 0.008, abs(a[1]) * 0.20 + abs(n[1]) * 0.008, 0.20), mats["sign"], collide=False)
    fj = UsdPhysics.FixedJoint.Define(stage, root + "/WorldFixed")
    fj.CreateBody1Rel().SetTargets([frame.GetPath()])
    for leaf in g["leaves"]:
        _build_leaf(stage, lay, d, g, leaf, root, frame, mats)
    return root


def _quat_yaw(deg):
    hh = math.radians(deg) / 2
    return Gf.Quatf(math.cos(hh), 0.0, 0.0, math.sin(hh))


def _build_leaf(stage, lay, d, g, leaf, root, frame, mats):
    b = _b()
    dp = lay["door_physics"]
    h, pt = d["height"], dp["panel_thickness"]
    lw, s = leaf["width"], leaf["open_sign"]
    badge = bool(d.get("access")) and len(g["leaves"]) == 2
    name = "Panel" if len(g["leaves"]) == 1 else f"Panel_{leaf['name']}"
    pp = f"{root}/{name}"
    pose = (float(leaf["hinge"][0]), float(leaf["hinge"][1]), 0.0)
    panel = UsdGeom.Xform.Define(stage, pp)
    b._xf(panel, pose, leaf["yaw_deg"])
    UsdPhysics.RigidBodyAPI.Apply(panel.GetPrim())
    UsdPhysics.MassAPI.Apply(panel.GetPrim()).CreateMassAttr(float(dp["panel_mass"]))
    b._tag(panel.GetPrim(), f"{d['id']}_{leaf['name']}", "door_leaf", active=leaf["active"], locked=leaf["locked"])
    mat = mats["maple"] if d.get("style") == "maple_vision" else mats["door"]
    window = (0.14 * lw, 0.66 * lw, 1.24, 1.98) if d.get("style") == "maple_vision" else None   # large dark vision panel, upper half
    notch = NOTCH if (badge and not leaf["active"]) else None
    for k, bx in enumerate(_leaf_boxes(lw, h, pt, window, notch)):
        _put(stage, f"{pp}/leaf_{k}", s, *bx, mat)
    if window:
        wx0, wx1, wz0, wz1 = window
        _put(stage, f"{pp}/glass", s, (wx0 + wx1) / 2, pt / 2, (wz0 + wz1) / 2, wx1 - wx0, 0.006, wz1 - wz0, mats["glass"])
    if notch:
        _put(stage, f"{pp}/strike_lip", s, lw - GAP - notch["x"] / 2, notch["lip_depth"] / 2, sum(notch["z"]) / 2,
             notch["x"], notch["lip_depth"], notch["z"][1] - notch["z"][0], mats["metal"])
        for k, zz in enumerate((0.03, h - 0.03)):   # flush bolts (visual)
            _put(stage, f"{pp}/flush_bolt_{k}", s, lw - GAP - 0.01, pt / 2, zz, 0.012, 0.012, 0.05, mats["metal"], collide=False)
    if d.get("style") == "maple_vision":   # steel kick plates both faces, overhead closer on the corridor face
        corridor_d = pt if d["swing"] == "in" else 0.0
        out_sign = 1.0 if corridor_d > 0 else -1.0
        for k, dd in enumerate((-0.001, pt + 0.001)):
            _put(stage, f"{pp}/kick_plate_{k}", s, lw / 2, dd, 0.160, lw - 0.04, 0.0015, 0.30, mats["steel"], collide=False)
        _put(stage, f"{pp}/closer_body", s, 0.20, corridor_d + out_sign * 0.035, h - 0.07, 0.30, 0.06, 0.065, mats["closer"], collide=False)
        _put(stage, f"{pp}/closer_arm", s, 0.30, corridor_d + out_sign * 0.07, h - 0.03, 0.28, 0.015, 0.012, mats["closer"], collide=False)
    elif not badge:   # single doors: pull bar on the swing side, push plate on the other
        hx = lw - 0.09
        b._cyl(stage, f"{pp}/pull_bar", (hx, s * 0.055, 1.05), 0.0125, 0.32, "Z", mats["metal"], collide=True)
        for k, zz in enumerate((0.92, 1.18)):
            b._cyl(stage, f"{pp}/pull_standoff_{k}", (hx, s * 0.0275, zz), 0.008, 0.055, "Y", mats["metal"])
        _put(stage, f"{pp}/push_plate", s, hx - 0.01, pt + 0.0015, 1.10, 0.10, 0.003, 0.30, mats["metal"], collide=False)
    if leaf["locked"] and not badge:
        for k, dd in enumerate((-0.006, pt + 0.006)):
            _put(stage, f"{pp}/lock_indicator_{k}", s, lw - 0.06, dd, 1.32, 0.05, 0.012, 0.08, mats["lock"], collide=False)
    hinge = UsdPhysics.RevoluteJoint.Define(stage, f"{root}/Hinge" if len(g["leaves"]) == 1 else f"{root}/Hinge_{leaf['name']}")
    hinge.CreateBody0Rel().SetTargets([frame.GetPath()]); hinge.CreateBody1Rel().SetTargets([panel.GetPath()])
    hinge.CreateAxisAttr("Z")
    hinge.CreateLocalPos0Attr(Gf.Vec3f(pose[0], pose[1], h / 2)); hinge.CreateLocalRot0Attr(_quat_yaw(leaf["yaw_deg"]))
    hinge.CreateLocalPos1Attr(Gf.Vec3f(0, 0, h / 2)); hinge.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))
    lo, hi = leaf["limits_deg"]
    hinge.CreateLowerLimitAttr(float(lo)); hinge.CreateUpperLimitAttr(float(hi))
    if not leaf["locked"]:   # door closer: spring towards a target 5 deg past closed, so it closes fully against the stop
        drv = UsdPhysics.DriveAPI.Apply(hinge.GetPrim(), "angular")
        drv.CreateTypeAttr("force"); drv.CreateTargetPositionAttr(-5.0 * (s if s else 1.0))
        drv.CreateStiffnessAttr(float(dp["closer_stiffness"])); drv.CreateDampingAttr(float(dp["closer_damping"]))
    if badge and leaf["active"]:
        _build_lockset(stage, d, leaf, pp, panel, mats, pt, h)


def _build_lockset(stage, d, leaf, pp, panel, mats, pt, h):
    """Mortise lever trim on both faces of the active leaf, latch bolt, card reader + key cylinder on the corridor face."""
    b = _b()
    lw, s = leaf["width"], leaf["open_sign"]
    xs = lw - GAP - 0.065                                   # spindle 65 mm from the meeting edge (backset ~70 mm)
    room_d = 0.0 if d["swing"] == "in" else pt
    corr_d = pt - room_d
    for side, dd in (("In", room_d), ("Out", corr_d)):
        out = 1.0 if dd == 0.0 else -1.0                   # leaf-y direction pointing away from this face is s*out
        lp = f"{pp}/Lever{side}"
        lever = UsdGeom.Xform.Define(stage, lp)
        b._xf(lever, (xs, -s * dd, LEVER_Z))
        UsdPhysics.RigidBodyAPI.Apply(lever.GetPrim())
        UsdPhysics.MassAPI.Apply(lever.GetPrim()).CreateMassAttr(0.30)
        b._tag(lever.GetPrim(), f"{d['id']}_lever_{side.lower()}", "door_lever", side="inside" if side == "In" else "outside",
               length_m=LEVER["length"], grip_diameter_m=LEVER["grip_d"])
        y = lambda off: s * out * off
        b._cyl(stage, f"{lp}/rose", (0, y(0.006), 0), LEVER["rose_d"] / 2, 0.012, "Y", mats["brushed"], collide=False)
        b._cyl(stage, f"{lp}/neck", (0, y(0.036), 0), 0.011, 0.048, "Y", mats["brushed"], collide=True)
        b._cyl(stage, f"{lp}/grip", (-LEVER["length"] / 2 + 0.005, y(LEVER["offset"]), 0), LEVER["grip_d"] / 2, LEVER["length"], "X", mats["brushed"], collide=True)
        b._cyl(stage, f"{lp}/return", (-LEVER["length"] + 0.01, y(LEVER["offset"] - 0.012), 0), LEVER["grip_d"] / 2, 0.026, "Y", mats["brushed"], collide=True)
        j = UsdPhysics.RevoluteJoint.Define(stage, f"{pp}/Lever{side}Joint")
        j.CreateBody0Rel().SetTargets([panel.GetPath()]); j.CreateBody1Rel().SetTargets([lever.GetPath()])
        j.CreateAxisAttr("Y")
        j.CreateLocalPos0Attr(Gf.Vec3f(xs, -s * dd, LEVER_Z)); j.CreateLocalRot0Attr(Gf.Quatf(1, 0, 0, 0))
        j.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0)); j.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))
        sgn = _press_sign(s, out)
        tr = LEVER["travel_deg"]
        j.CreateLowerLimitAttr(-tr if sgn < 0 else 0.0); j.CreateUpperLimitAttr(0.0 if sgn < 0 else tr)
        drv = UsdPhysics.DriveAPI.Apply(j.GetPrim(), "angular")
        drv.CreateTypeAttr("force"); drv.CreateTargetPositionAttr(0.0)
        drv.CreateStiffnessAttr(LEVER["stiffness_nm_per_deg"]); drv.CreateDampingAttr(0.002)
        j.GetPrim().SetCustomDataByKey("crossbot:press_sign", float(sgn))
    bp = f"{pp}/Bolt"
    bolt = UsdGeom.Xform.Define(stage, bp)
    dmid = sum(BOLT["depth"]) / 2
    b._xf(bolt, (lw - GAP, -s * dmid, LEVER_Z))
    UsdPhysics.RigidBodyAPI.Apply(bolt.GetPrim())
    UsdPhysics.MassAPI.Apply(bolt.GetPrim()).CreateMassAttr(0.05)
    b._box(stage, f"{bp}/bolt", ((BOLT["throw"] - BOLT["back"]) / 2, 0, 0), (BOLT["throw"] + BOLT["back"], BOLT["depth"][1] - BOLT["depth"][0], BOLT["height"]), mats["metal"])
    bj = UsdPhysics.PrismaticJoint.Define(stage, f"{pp}/BoltJoint")
    bj.CreateBody0Rel().SetTargets([panel.GetPath()]); bj.CreateBody1Rel().SetTargets([bolt.GetPath()])
    bj.CreateAxisAttr("X")
    bj.CreateLocalPos0Attr(Gf.Vec3f(lw - GAP, -s * dmid, LEVER_Z)); bj.CreateLocalRot0Attr(Gf.Quatf(1, 0, 0, 0))
    bj.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0)); bj.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))
    bj.CreateLowerLimitAttr(-BOLT["travel"]); bj.CreateUpperLimitAttr(0.0)
    drv = UsdPhysics.DriveAPI.Apply(bj.GetPrim(), "linear")
    drv.CreateTypeAttr("force"); drv.CreateTargetPositionAttr(0.0); drv.CreateStiffnessAttr(3000.0); drv.CreateDampingAttr(30.0)
    # corridor face: slim black reader with red/green LED, key cylinder between reader and lever
    cs = -1.0 if corr_d > 0 else 1.0
    rdr = b._box(stage, f"{pp}/CardReader", (xs, -s * (corr_d - cs * 0.011), READER_Z), (0.045, 0.022, 0.11), mats["closer_black"], collide=True)
    b._tag(rdr.GetPrim(), f"{d['id']}_card_reader", "card_reader")
    b._cyl(stage, f"{pp}/key_cylinder", (xs, -s * (corr_d - cs * 0.006), CYLINDER_Z), 0.014, 0.012, "Y", mats["brushed"], collide=False)
    for col in ("red", "green"):
        led = b._box(stage, f"{pp}/led_{col}", (xs, -s * (corr_d - cs * 0.0225), READER_Z + 0.04), (0.010, 0.002, 0.010), mats[f"led_{col}"], collide=False)
        if col == "green":
            UsdGeom.Imageable(led).CreateVisibilityAttr("invisible")


def _press_sign(s, out):
    """Sign of the lever joint angle that moves the handle end (leaf x < 0 of the spindle) downwards."""
    # rotation about the joint +y axis (leaf frame) by +theta: z' = -x sin(theta) + z cos(theta); handle end x < 0 -> z' > 0
    return -1.0


def build_badge_card(stage, lay, card, mats):
    """Badge in a rigid holder (86 x 54 x 3 mm, 12 g): a dynamic prop a robot hand can pick up."""
    b = _b()
    path = f"/World/Props/{card['id']}"
    holder = UsdGeom.Xform.Define(stage, path)
    b._xf(holder, card["pos"], card.get("facing", 0.0))
    b._tag(holder.GetPrim(), card["id"], "badge_card", door=card["door"])
    UsdPhysics.RigidBodyAPI.Apply(holder.GetPrim())
    UsdPhysics.MassAPI.Apply(holder.GetPrim()).CreateMassAttr(0.012)
    b._box(stage, path + "/card", (0, 0, 0.0015), (0.086, 0.054, 0.003), mats["card"])
    b._box(stage, path + "/stripe", (0, -0.012, 0.0031), (0.08, 0.01, 0.0004), mats["closer_black"], collide=False)
    return path
