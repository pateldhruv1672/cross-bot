"""Badge-access lockset for the coffee lab's double door.

LatchLogic is pure Python (tested without Isaac). DoorRuntime binds it to the articulated door in a running Isaac
stage: every physics step it reads the hinge angle, both lever angles and the badge card's distance to the reader,
and drives the latch bolt (thrown / retracted). Mechanics stay physical: the thrown bolt catches the strike lip on the
bolted leaf, so the door only opens when the bolt is retracted AND someone pushes or pulls the leaf.

Lockset function (storeroom-style with access control):
  room side   lever past retract_deg -> bolt retracts (free egress, always)
  corridor    badge card within badge_radius_m of the reader -> unlocked for unlock_seconds (logged);
              while unlocked, corridor lever past retract_deg -> bolt retracts; otherwise the lever turns but the
              bolt stays thrown ("denied" logged once per press)
  open door   bolt held retracted while the leaf is open > open_deg; it is thrown again when the closer brings
              the leaf back under relatch_deg (models the bevelled latch).
Usage in an Isaac script (after the stage is open and playing):
    from coffee_door_runtime import DoorRuntime
    rt = DoorRuntime(stage, "main_entrance", card_path="/World/Props/badge_card"); rt.start()
    ... rt.events  (list of dicts), rt.state()
"""
import json, math, time

import numpy as np


class LatchLogic:
    def __init__(self, unlock_seconds=5.0, retract_deg=20.0, badge_radius_m=0.04, open_deg=2.0, relatch_deg=1.0):
        self.unlock_seconds, self.retract_deg, self.badge_radius_m = unlock_seconds, retract_deg, badge_radius_m
        self.open_deg, self.relatch_deg = open_deg, relatch_deg
        self.unlocked_until = -1e9
        self.card_present = False
        self.retracted = False
        self.denied_latch = False
        self.events = []

    def _ev(self, t, kind, **kw):
        self.events.append({"t": round(float(t), 3), "event": kind, **kw})

    def update(self, t, door_deg, lever_in_deg, lever_out_deg, card_dist_m):
        # hysteresis: a card counts as presented inside badge_radius_m and as removed beyond 1.5x that distance
        lim = self.badge_radius_m * (1.5 if self.card_present else 1.0)
        present = card_dist_m is not None and card_dist_m <= lim
        if present and not self.card_present:
            self.unlocked_until = t + self.unlock_seconds
            self._ev(t, "badge_accepted", distance_m=round(float(card_dist_m), 4), unlocked_until=round(self.unlocked_until, 3))
        self.card_present = present
        unlocked = t < self.unlocked_until
        if not unlocked and getattr(self, "_was_unlocked", False):
            self._ev(t, "relocked")
        self._was_unlocked = unlocked
        inside = abs(lever_in_deg) >= self.retract_deg
        outside = abs(lever_out_deg) >= self.retract_deg
        if outside and not unlocked and not self.denied_latch:
            self._ev(t, "outside_lever_denied")
        self.denied_latch = outside and not unlocked
        is_open = abs(door_deg) > self.open_deg
        want = inside or (outside and unlocked) or (self.retracted and abs(door_deg) > self.relatch_deg) or is_open
        if want != self.retracted:
            self._ev(t, "bolt_retracted" if want else "bolt_thrown",
                     by="inside_lever" if inside else "outside_lever" if (outside and unlocked) else "door_open" if want else "closer")
            self.retracted = want
        return {"bolt_retracted": self.retracted, "unlocked": unlocked, "inside_pressed": inside, "outside_pressed": outside}


def _quat_xyzw_to_R(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class DoorRuntime:
    """Isaac-side binding of LatchLogic to /World/Doors/<door_id> (built by coffee_doors.py)."""

    def __init__(self, stage, door_id, card_path=None, log_path=None, **logic_kw):
        from pxr import UsdPhysics
        self.stage = stage
        root = f"/World/Doors/{door_id}"
        p = stage.GetPrimAtPath(root)
        self.active = next(c for c in p.GetChildren() if c.GetName().startswith("Panel_") and c.GetCustomDataByKey("crossbot:active"))
        ap = str(self.active.GetPath())
        self.panel, self.lever_in, self.lever_out = ap, ap + "/LeverIn", ap + "/LeverOut"
        self.reader = ap + "/CardReader"
        self.bolt_drive = UsdPhysics.DriveAPI(stage.GetPrimAtPath(ap + "/BoltJoint"), "linear")
        self.led = {c: stage.GetPrimAtPath(f"{ap}/led_{c}") for c in ("red", "green")}
        self.card_path = card_path
        self.logic = LatchLogic(**logic_kw)
        self.log_path = log_path
        self.rest_R = None
        self.t = 0.0
        self.sub = None
        self.last = {}

    def _pose(self, path):
        from omni.physx import get_physx_interface
        tr = get_physx_interface().get_rigidbody_transformation(path)
        if not tr or not tr.get("ret_val", True):
            return None, None
        return np.array(tr["position"], float), _quat_xyzw_to_R(tr["rotation"])

    def _card_pos(self):
        if not self.card_path:
            return None
        p, _ = self._pose(self.card_path)
        if p is None:
            from pxr import UsdGeom
            m = UsdGeom.Xformable(self.stage.GetPrimAtPath(self.card_path)).ComputeLocalToWorldTransform(0)
            p = np.array(m.ExtractTranslation())
        return p

    def angles(self):
        pp, Rp = self._pose(self.panel)
        if self.rest_R is None:
            self.rest_R = Rp
        rel = self.rest_R.T @ Rp
        door = math.degrees(math.atan2(rel[1, 0], rel[0, 0]))
        out = {"door_deg": door}
        for k, path in (("lever_in_deg", self.lever_in), ("lever_out_deg", self.lever_out)):
            _, Rl = self._pose(path)
            r = Rp.T @ Rl                                     # lever in the panel frame; rotation about panel y
            out[k] = math.degrees(math.atan2(r[0, 2], r[0, 0]))
        return out

    def reader_pos(self):
        from pxr import UsdGeom
        pp, Rp = self._pose(self.panel)
        loc = UsdGeom.Xformable(self.stage.GetPrimAtPath(self.reader)).GetLocalTransformation()
        return pp + Rp @ np.array(loc.ExtractTranslation())

    def step(self, dt):
        self.t += dt
        a = self.angles()
        c = self._card_pos()
        dist = None if c is None else float(np.linalg.norm(c - self.reader_pos()))
        st = self.logic.update(self.t, a["door_deg"], a["lever_in_deg"], a["lever_out_deg"], dist)
        if st["bolt_retracted"] != self.last.get("bolt_retracted"):
            self.bolt_drive.GetTargetPositionAttr().Set(-0.021 if st["bolt_retracted"] else 0.0)
        if st["unlocked"] != self.last.get("unlocked"):
            from pxr import UsdGeom
            UsdGeom.Imageable(self.led["green"]).GetVisibilityAttr().Set("inherited" if st["unlocked"] else "invisible")
            UsdGeom.Imageable(self.led["red"]).GetVisibilityAttr().Set("invisible" if st["unlocked"] else "inherited")
        self.last = {**st, **a, "card_dist_m": dist, "t": self.t}
        if self.log_path and self.logic.events:
            with open(self.log_path, "a", encoding="utf-8") as f:
                for e in self.logic.events:
                    f.write(json.dumps(e) + "\n")
            self.logic.events_logged = getattr(self.logic, "events_logged", []) + self.logic.events
            self.logic.events = []

    @property
    def events(self):
        return getattr(self.logic, "events_logged", []) + self.logic.events

    def start(self):
        from omni.physx import get_physx_interface
        self.sub = get_physx_interface().subscribe_physics_step_events(self.step)
        return self

    def stop(self):
        self.sub = None

    def state(self):
        return dict(self.last)
