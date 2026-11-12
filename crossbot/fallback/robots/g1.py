"""Fallback API for the Unitree G1 (tray carrying).

Tray pose from the G1 head D435i through perception (never the layout or simulator state); tray-level grasp, lift and
carry through the existing G1 tray controller (g1/tray-carry workstream), driven only through the ActuatorGate with
step {'action': 'tray', 'args': {'op': 'grasp'|'lift'|'lower'|'release', 'tray_pose': measured target}}; navigation
goals are memory entities resolved by the runtime's Nav2 stack (step {'action': 'navigate_to', 'target': goal_id}).
Status: interface implemented; the controller adapter is owned by the G1 tray workstream and physics is not verified.
"""
from __future__ import annotations
from typing import Any, Dict

from ..api import PrimitiveFailed, RobotAPI, primitive
from ..perception import perceive

SENSORS = ["head_d435i"]


class G1API(RobotAPI):
    robot_label = "Unitree G1 humanoid (two hands, head RealSense D435i, MID-360 lidar)"
    skills = {"pick": "pick up the {object} with both hands, keeping it level",
              "carry": "carry the {object} to {dest}",
              "place": "put the {object} down on the {target}, keeping it level"}
    # Runtime -> fallback parameter contract (catalog pick {object}, carry {object, dest}, place {object, target}).
    # carry keeps accepting the earlier API-native name `target` for its destination (same meaning).
    param_contract = {
        "pick": {"object": {"keys": ("object",), "required": True}},
        "carry": {"object": {"keys": ("object",), "required": True}, "dest": {"keys": ("dest", "target"), "required": True}},
        "place": {"object": {"keys": ("object",), "required": True}, "target": {"keys": ("target",), "required": True}},
    }

    def __init__(self, ctx, **kw):
        super().__init__(ctx, **kw)
        self.lifted: Dict[str, Dict[str, Any]] = {}       # concept -> measurement before this program's grasp_tray lifted it

    def verification_problem(self, skill, params):
        if skill in ("pick", "place") and not callable(getattr(self.ctx, "perceive", None)):
            return "the adapter provides no perception service for a fresh after-check"
        if skill == "carry" and not callable(getattr(self.ctx, "check_effect", None)):
            return ("no measured arrival/hold check from the adapter (ctx.check_effect near(dest) and held_by(object)); "
                    "the G1 fallback API has no localisation of its own")
        return None

    def examples(self) -> str:
        return """objects = ['tray', 'counter', 'customer table']
# pick up the tray with both hands, keeping it level
grasp_tray('tray')
objects = ['tray', 'customer table']
# carry the tray to customer_3
navigate_to('customer_3')
objects = ['tray', 'customer table']
# put the tray down on the customer table, keeping it level
place_tray('tray', 'customer table')"""

    def _detect(self, prim, concept):
        t = perceive(self.ctx, prim, concept, SENSORS, max_age_s=2.0, max_sigma_m=0.03)
        self.evidence.append(t.get("obs_id")); return t

    @primitive("detect(concept) -> fresh head-camera measurement {'pos','cov','sigma','obs_id','extent'}")
    def detect(self, concept):
        return self._detect("detect", concept)

    @primitive("grasp_tray(concept) -> tray target: measure the tray, both hands on the short rims, lift level, verify", actuates=True)
    def grasp_tray(self, concept):
        t = self._detect("grasp_tray", concept)
        self._execute("grasp_tray", {"action": "tray", "target": concept, "args": {"op": "grasp", "tray_pose": t}})
        self._execute("grasp_tray", {"action": "tray", "target": concept, "args": {"op": "lift", "height_m": 0.08}})
        t2 = self._detect("grasp_tray", concept)
        if t2["pos"][2] - t["pos"][2] < 0.04:
            raise PrimitiveFailed("grasp_tray", "tray did not rise with the hands", actuated=True, evidence=[t2.get("obs_id")])
        self.lifted[concept] = {"z0": float(t["pos"][2]), "obs_id": t.get("obs_id")}
        return t2

    @primitive("navigate_to(goal_id): Nav2 to a memory entity / place id (refreshed by the runtime before the goal)", actuates=True)
    def navigate_to(self, goal_id):
        self._execute("navigate_to", {"action": "navigate_to", "target": str(goal_id), "args": {}})
        return True

    @primitive("place_tray(concept, surface_concept): measure the surface, lower level, release, verify", actuates=True)
    def place_tray(self, concept, surface_concept):
        s = self._detect("place_tray", surface_concept)
        self._execute("place_tray", {"action": "tray", "target": concept, "args": {"op": "lower", "surface": s}})
        self._execute("place_tray", {"action": "tray", "target": concept, "args": {"op": "release"}})
        return self._detect("place_tray", concept)

    def verify_skill(self, skill, params):
        """For NORMALIZED params. pick: this program lifted the object and a fresh measurement shows it >= 4 cm above
        where it was measured before the lift. place: fresh tray/surface measurements. carry: the adapter's measured
        effects near(dest) and held_by(object)."""
        if skill == "carry":
            chk = getattr(self.ctx, "check_effect", None)
            if not callable(chk):
                return {"verified": None, "reason": "no measured arrival/hold check", "evidence": []}
            a = chk("near", params.get("dest")) or {}; h = chk("held_by", params.get("object")) or {}
            ok = a.get("verified") is True and h.get("verified") is True
            return {"verified": ok if (a.get("verified") is not None and h.get("verified") is not None) else None,
                    "reason": f"arrival: {a.get('reason')}; hold: {h.get('reason')}",
                    "evidence": list(a.get("evidence", [])) + list(h.get("evidence", []))}
        try:
            t = self._detect("verify", params.get("object", "tray"))
        except PrimitiveFailed as e:
            return {"verified": None, "reason": e.reason, "evidence": []}
        if skill == "pick":
            rec = self.lifted.get(params.get("object"))
            if rec is None:
                return {"verified": False, "reason": "this program did not lift the object (no grasp_tray record)", "evidence": [t.get("obs_id")]}
            ok = t["pos"][2] - rec["z0"] >= 0.04
            return {"verified": ok, "reason": "object lifted (fresh measurement)" if ok else "object not raised above its pre-grasp height",
                    "evidence": [rec.get("obs_id"), t.get("obs_id")]}
        if skill == "place" and params.get("target"):
            s = self._detect("verify", params["target"])
            ok = abs(t["pos"][0] - s["pos"][0]) < 0.25 and abs(t["pos"][1] - s["pos"][1]) < 0.25 and t["pos"][2] > s["pos"][2]
            return {"verified": ok, "reason": "tray on surface" if ok else "tray not on surface", "evidence": [t["obs_id"], s["obs_id"]]}
        return {"verified": None, "reason": f"{skill} effect is checked by the runtime in memory", "evidence": [t.get("obs_id")]}
