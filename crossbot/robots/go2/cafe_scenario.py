"""Host-side customer arrival for the shared café host (scenario, not robot behaviour; LIVE_CAFE.md 'Scenario').

    --scenario crossbot.robots.go2.cafe_scenario:customer_arrival[?...]      (cafe_host passes factory(host); kwargs via env, below)

One customer (an Isaac Sim character of the lab's own assets) waits outside the main entrance, walks in through the door and
sits on a free chair. Split from tools/e2e/go2_customer_executor.py (Customer, DoorOperator), unchanged in motion:
  * walk/sit is a PROCEDURAL cycle authored on the character's own skeleton, moved KINEMATICALLY along a path authored on
    the lab map; the walking character has no collider (scripted actor, fallback S1 in the Go2 results' context);
  * the door's active leaf is opened by a scripted door operator (bolt retracted, hinge drive to 80 deg), then handed back
    to its closer.
emit(kind, **kw) writes SCORING TRUTH to <run>/scenario.jsonl only. Nothing here writes shared memory, issues commands or
talks to any robot; robots learn about the customer only through their own sensors.

Timing is relative to the moment the character's skeleton is bound (asset loaded), so a slow asset load never makes the
customer appear mid-path. Options (environment, so the host's --scenario stays module:factory):
  CROSSBOT_CAFE_CUSTOMER_ASSET_OF  layout person whose asset is used and whose posed stand-in is replaced (default guest_1)
  CROSSBOT_CAFE_CUSTOMER_SEAT      free chair (layout prop id, default chair_c_s1)
  CROSSBOT_CAFE_CUSTOMER_DELAY     sim s after binding before walking (default 45)
  CROSSBOT_CAFE_CUSTOMER_SPEED     m/s (default 0.95)
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _rot_from_to(a, b):
    a = a / np.linalg.norm(a); b = b / np.linalg.norm(b)
    v = np.cross(a, b); c = float(np.dot(a, b))
    if np.linalg.norm(v) < 1e-9:
        if c > 0:
            return np.eye(3)
        axis = np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0]); axis /= np.linalg.norm(axis)
        return 2 * np.outer(axis, axis) - np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * (1 / (1 + c))


def _n(v):
    v = np.asarray(v, float); return v / np.linalg.norm(v)


def seat_xy(props, seat_id, back=0.06):
    s = props[seat_id]; yaw = math.radians(float(s.get("facing", 0.0)))
    return np.array(s["pos"][:2], float) - back * np.array([math.cos(yaw), math.sin(yaw)])


def customer_path(seat):
    """Corridor -> active (west) leaf of the main entrance -> aisle between tables A and B -> beside the chair (west side)."""
    side = seat + np.array([-0.55, -0.05])
    return [np.array([1.05, -1.35]), np.array([1.05, 0.85]), np.array([2.80, 2.20]), np.array([2.80, side[1]]), side]


class Customer:
    STRIDE = 1.30

    def __init__(self, stage, lay, props, pid, seat_id, delay, speed):
        from pxr import UsdGeom
        self.stage, self.pid, self.seat_id, self.delay, self.speed = stage, pid, seat_id, delay, speed
        people = {pp["id"]: pp for pp in lay.get("people", [])}
        asset = lay["assets"][(people.get(pid) or {}).get("asset", "person_f_business")]
        self.front = float(asset.get("front_yaw_offset", 90.0))
        root = os.environ.get("CROSSBOT_ISAAC_ASSETS_ROOT", lay["isaac_assets_root"])
        self.url = root.rstrip("/") + "/" + asset["path"]
        static = stage.GetPrimAtPath(f"/World/People/{pid}")
        self.replaced = None
        if static:
            static.SetActive(False); self.replaced = f"/World/People/{pid}"
        s = props[seat_id]
        if s.get("semantic") != "seat":
            raise ValueError(f"{seat_id} is not a seat")
        self.seat_yaw = float(s.get("facing", 0.0)); self.seat_xy = seat_xy(props, seat_id); self.table = s.get("table")
        self.path = customer_path(self.seat_xy)
        self.seg = [float(np.linalg.norm(b - a)) for a, b in zip(self.path[:-1], self.path[1:])]
        self.walk_len = sum(self.seg)
        self.path_prim = "/World/People/customer_live"
        holder = UsdGeom.Xform.Define(stage, self.path_prim)
        holder.ClearXformOpOrder()
        self.op_t = holder.AddTranslateOp(); self.op_r = holder.AddRotateZOp()
        holder.GetPrim().SetCustomDataByKey("crossbot:id", "customer_live")
        holder.GetPrim().SetCustomDataByKey("crossbot:semantic", "person")
        ch = stage.DefinePrim(self.path_prim + "/character", "Xform")
        ch.GetReferences().AddReference(self.url)
        self.op_t.Set((float(self.path[0][0]), float(self.path[0][1]), 0.0))
        self.phase, self.xy, self.heading, self.ready = "outside", self.path[0].copy(), 90.0, False

    def try_bind(self, t):
        from pxr import Gf, Usd, UsdSkel
        char = self.stage.GetPrimAtPath(self.path_prim + "/character")
        skp = next((p for p in Usd.PrimRange(char) if p.IsA(UsdSkel.Skeleton)), None) if char else None
        if skp is None:
            return False
        sk = UsdSkel.Skeleton(skp)
        jt = sk.GetJointsAttr().Get()
        topo = UsdSkel.Topology(jt)
        self.par = [topo.GetParent(i) for i in range(len(jt))]
        self.idx = {str(j).split("/")[-1]: i for i, j in enumerate(jt)}
        self.L0 = [np.array(m, float).T for m in sk.GetRestTransformsAttr().Get()]
        W0 = self._worlds(self.L0)
        P = lambda n: W0[self.idx[n]][:3, 3]
        self.up = np.array([0.0, 0.0, 1.0]) if P("Head")[2] > P("Hip")[2] else np.array([0.0, 1.0, 0.0])
        left = P("L_Thigh") - P("R_Thigh"); left -= self.up * np.dot(left, self.up); self.left = left / np.linalg.norm(left)
        self.fwd = np.cross(self.left, self.up)
        self.ankle0 = float(np.dot((P("L_Foot") + P("R_Foot")) / 2, self.up))
        anim = UsdSkel.Animation.Define(self.stage, self.path_prim + "/live_motion")
        anim.CreateJointsAttr(jt)
        self.a_tr, self.a_rot = anim.CreateTranslationsAttr(), anim.CreateRotationsAttr()
        anim.CreateScalesAttr([Gf.Vec3h(1, 1, 1)] * len(jt))
        UsdSkel.BindingAPI.Apply(skp).CreateAnimationSourceRel().SetTargets([anim.GetPath()])
        self.t_walk0 = t + self.delay
        self.t_walk1 = self.t_walk0 + self.walk_len / self.speed
        self.t_sit1 = self.t_walk1 + 1.8
        self.ready = True
        self.update(t)
        return {"joints": len(jt), "url": self.url, "t_bind": round(t, 3)}

    def _worlds(self, L):
        W = [None] * len(L)
        for i in range(len(L)):
            W[i] = L[i] if self.par[i] < 0 else W[self.par[i]] @ L[i]
        return W

    def _aim(self, L, bone, child, d):
        W = self._worlds(L)
        i, c = self.idx[bone], self.idx[child]
        v = W[c][:3, 3] - W[i][:3, 3]
        Rw = _rot_from_to(v, np.asarray(d, float)) @ W[i][:3, :3]
        p = self.par[i]
        L[i][:3, :3] = W[p][:3, :3].T @ Rw if p >= 0 else Rw

    def pose(self, phi, amp, sit):
        from pxr import Gf
        up, fwd = self.up, self.fwd
        L = [m.copy() for m in self.L0]
        for s, side in (("L", 1.0), ("R", -1.0)):
            out = self.left * side
            ph = phi + (0.0 if s == "L" else math.pi)
            th = math.radians(24.0) * amp * math.sin(ph)
            kn = math.radians(6.0 + 52.0 * amp * max(0.0, math.cos(ph)) ** 1.5)
            al = -math.radians(20.0) * amp * math.sin(ph)
            thw = _n(-up * math.cos(th) + fwd * math.sin(th) + out * 0.03)
            caw = _n(-up * math.cos(th - kn) + fwd * math.sin(th - kn) + out * 0.02)
            uaw = _n(-up * math.cos(al) + fwd * math.sin(al) + out * 0.16)
            faw = _n(-up * math.cos(al + 0.30) + fwd * math.sin(al + 0.30) - out * 0.05)
            ths = _n(fwd * math.cos(math.radians(8)) - up * math.sin(math.radians(8)) + out * 0.08)
            cas = _n(-up + fwd * 0.08)
            uas = _n(-up * 0.85 + fwd * 0.42 + out * 0.10)
            fas = _n(fwd * 0.85 + up * 0.02 - out * 0.35)
            b = float(sit)
            self._aim(L, f"{s}_Thigh", f"{s}_Calf", _n((1 - b) * thw + b * ths))
            self._aim(L, f"{s}_Calf", f"{s}_Foot", _n((1 - b) * caw + b * cas))
            self._aim(L, f"{s}_Upperarm", f"{s}_Forearm", _n((1 - b) * uaw + b * uas))
            self._aim(L, f"{s}_Forearm", f"{s}_Hand", _n((1 - b) * faw + b * fas))
        W = self._worlds(L)
        low = min(float(np.dot(W[self.idx["L_Foot"]][:3, 3], up)), float(np.dot(W[self.idx["R_Foot"]][:3, 3], up)))
        L[self.idx["Hip"]][:3, 3] += up * (self.ankle0 - low)
        mats = [Gf.Matrix4d(*[float(x) for x in m.T.flatten()]) for m in L]
        self.a_tr.Set([Gf.Vec3f(*m.ExtractTranslation()) for m in mats])
        self.a_rot.Set([Gf.Quatf(m.ExtractRotationQuat()) for m in mats])

    def _along(self, s):
        for a, b, l in zip(self.path[:-1], self.path[1:], self.seg):
            if s <= l:
                d = (b - a) / max(l, 1e-9)
                return a + d * s, math.degrees(math.atan2(d[1], d[0]))
            s -= l
        a, b = self.path[-2], self.path[-1]
        return b.copy(), math.degrees(math.atan2(*(b - a)[::-1]))

    def update(self, t):
        if not self.ready:
            return
        from pxr import Gf
        if t < self.t_walk0:
            self.phase = "outside"; self.xy, self.heading = self.path[0].copy(), 90.0; phi, amp, sit = 0.0, 0.0, 0.0
        elif t < self.t_walk1:
            self.phase = "walking"
            s = (t - self.t_walk0) * self.speed
            self.xy, h = self._along(s)
            dh = _wrap(math.radians(h - self.heading))
            self.heading = math.degrees(math.radians(self.heading) + dh * 0.25)
            ramp = min(1.0, (t - self.t_walk0) / 0.6, (self.t_walk1 - t) / 0.6)
            phi, amp, sit = 2 * math.pi * s / self.STRIDE, max(0.0, ramp), 0.0
        elif t < self.t_sit1:
            self.phase = "sitting_down"
            u = (t - self.t_walk1) / (self.t_sit1 - self.t_walk1); e = u * u * (3 - 2 * u)
            self.xy = (1 - e) * self.path[-1] + e * self.seat_xy
            if not hasattr(self, "h_end"):
                self.h_end = self.heading
            self.heading = self.h_end + math.degrees(_wrap(math.radians(self.seat_yaw - self.h_end))) * min(1.0, e * 1.5)
            phi, amp, sit = 0.0, 0.0, e
        else:
            self.phase = "seated"; self.xy, self.heading = self.seat_xy.copy(), self.seat_yaw; phi, amp, sit = 0.0, 0.0, 1.0
        self.op_t.Set(Gf.Vec3d(float(self.xy[0]), float(self.xy[1]), 0.0))
        self.op_r.Set(float(self.heading + self.front))
        self.pose(phi, amp, sit)


class DoorOperator:
    """Scripted operator for the main entrance active leaf (bolt retract + hinge drive), then back to its closer."""

    def __init__(self, stage, lay, CL, door_id="main_entrance"):
        from pxr import Usd, UsdPhysics
        self.ok, self.state = False, "closed"
        d = next(x for x in lay["doors"] if x["id"] == door_id)
        self.open_sign = float(CL.door_geometry(lay, d)["open_sign"])
        root = stage.GetPrimAtPath(f"/World/Doors/{door_id}")
        if not root:
            self.info = {"error": f"/World/Doors/{door_id} missing"}; return
        act = next((c for c in root.GetChildren() if c.GetName().startswith("Panel") and c.GetCustomDataByKey("crossbot:active")), None) \
            or next(c for c in root.GetChildren() if c.GetName().startswith("Panel"))
        ap_ = str(act.GetPath()); self.hinge = None
        for p in Usd.PrimRange(root):
            if p.IsA(UsdPhysics.RevoluteJoint) and "Hinge" in p.GetName():
                j = UsdPhysics.RevoluteJoint(p)
                if ap_ in [str(x) for x in (j.GetBody0Rel().GetTargets() + j.GetBody1Rel().GetTargets())]:
                    self.hinge = p
        self.bolt = stage.GetPrimAtPath(ap_ + "/BoltJoint")
        self.hd = UsdPhysics.DriveAPI(self.hinge, "angular") if self.hinge else None
        self.bd = UsdPhysics.DriveAPI(self.bolt, "linear") if self.bolt else None
        if self.hd:
            self.orig = {k: getattr(self.hd, f"Get{k}Attr")().Get() for k in ("TargetPosition", "Stiffness", "Damping")}
            self.bolt_orig = self.bd.GetTargetPositionAttr().Get() if self.bd else None
            self.ok = True
        self.info = {"panel": ap_, "hinge": str(self.hinge.GetPath()) if self.hinge else None, "open_sign": self.open_sign}

    def open(self, deg=80.0):
        if self.ok:
            if self.bd:
                self.bd.GetTargetPositionAttr().Set(-0.022)
            self.hd.GetTargetPositionAttr().Set(self.open_sign * deg)
            self.hd.GetStiffnessAttr().Set(3.0); self.hd.GetDampingAttr().Set(1.2)
        self.state = "opening"

    def release(self):
        if self.ok:
            for k, v in self.orig.items():
                if v is not None:
                    getattr(self.hd, f"Get{k}Attr")().Set(v)
        self.state = "closing"

    def rethrow(self):
        if self.ok and self.bd and self.bolt_orig is not None:
            self.bd.GetTargetPositionAttr().Set(self.bolt_orig)
        self.state = "closed"


class CustomerArrival:
    def __init__(self, host, asset_of=None, seat=None, delay=None, speed=None):
        e = os.environ.get
        self.asset_of = asset_of or e("CROSSBOT_CAFE_CUSTOMER_ASSET_OF", "guest_1")
        self.seat = seat or e("CROSSBOT_CAFE_CUSTOMER_SEAT", "chair_c_s1")
        self.delay = float(delay if delay is not None else e("CROSSBOT_CAFE_CUSTOMER_DELAY", 45.0))
        self.speed = float(speed if speed is not None else e("CROSSBOT_CAFE_CUSTOMER_SPEED", 0.95))
        self.host, self.c, self.door, self.emit, self.marks, self.last_pose_t = host, None, None, None, set(), -1e9

    def setup(self, stage, world, lab_frame, emit):
        p = str(REPO / "tools" / "envs")
        if p not in sys.path:
            sys.path.insert(0, p)
        import coffee_layout as CL
        lay = CL.load()
        props = {q["id"]: q for q in CL.all_props(lay)}
        self.emit = emit
        self.c = Customer(stage, lay, props, self.asset_of, self.seat, self.delay, self.speed)
        self.door = DoorOperator(stage, lay, CL, "main_entrance")
        emit("scenario_setup", scenario="customer_arrival", asset_of=self.asset_of, replaced_prim=self.c.replaced, seat=self.seat,
             table=self.c.table, seat_xy=[round(float(v), 3) for v in self.c.seat_xy], path=[[round(float(v), 3) for v in q] for q in self.c.path],
             walk_m=round(self.c.walk_len, 2), delay_after_bind_s=self.delay, speed=self.speed, door=self.door.info,
             motion="procedural walk/sit on the character skeleton, kinematic path, no collider (scripted actor S1)")

    def step(self, sim_t, dt):
        c, d = self.c, self.door
        if c is None:
            return
        if not c.ready:
            b = c.try_bind(sim_t)
            if b:
                self.emit("customer_bound", **b, t_walk=[round(c.t_walk0, 2), round(c.t_walk1, 2)], t_seated=round(c.t_sit1, 2))
            return
        c.update(sim_t)
        if d.state == "closed" and sim_t >= c.t_walk0 - 1.4 and c.phase in ("outside", "walking") and "door_open" not in self.marks:
            d.open(); self.marks.add("door_open"); self.emit("door_open", by="scripted door operator")
        if d.state == "opening" and c.phase != "outside" and c.xy[1] > 1.6:
            d.release(); self.closing_t = sim_t; self.emit("door_released_to_closer")
        if d.state == "closing" and sim_t - getattr(self, "closing_t", sim_t) > 6.0:
            d.rethrow(); self.emit("door_bolt_rethrown")
        if c.phase == "walking" and c.xy[1] > 0.0 and "through" not in self.marks:
            self.marks.add("through"); self.emit("customer_through_door", xy=[round(float(v), 3) for v in c.xy])
        if c.phase == "seated" and "seated" not in self.marks:
            self.marks.add("seated")
            self.emit("customer_seated", seat=c.seat_id, table=c.table, xy=[round(float(v), 3) for v in c.seat_xy])
        if c.phase != "seated" and c.phase != "outside" and sim_t - self.last_pose_t >= 1.0:
            self.last_pose_t = sim_t
            self.emit("customer_pose", phase=c.phase, xy=[round(float(v), 3) for v in c.xy], heading_deg=round(c.heading, 1))

    def stop(self):
        if self.emit and self.c is not None:
            self.emit("scenario_stop", customer_phase=self.c.phase, door=getattr(self.door, "state", None))


def customer_arrival(host, **kw):
    """--scenario crossbot.robots.go2.cafe_scenario:customer_arrival"""
    return CustomerArrival(host, **kw)
