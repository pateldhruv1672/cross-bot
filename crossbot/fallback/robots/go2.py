"""Fallback API for the Unitree Go2: navigation and exploration through Nav2 only.

No locomotion changes: the body below the ActuatorGate is the stock controller (hardware) or the labelled simulation
surrogate. Programs may only send Nav2 goals to memory entities/regions and request frontier exploration.
"""
from __future__ import annotations

from ..api import RobotAPI, primitive
from ..perception import perceive


class Go2API(RobotAPI):
    robot_label = "Unitree Go2 quadruped (front D435i, L1 lidar), navigation only"
    skills = {"navigate_to": "go to {target}"}
    param_contract = {"navigate_to": {"target": {"keys": ("target",), "required": True}}}
    # Declined in every form (audit concern 3): no semantically equivalent program exists with these primitives.
    unsupported = {
        "survey": ("catalog survey(targets: entity_list) visits EVERY listed area and looks at everything there (effect "
                   "inspected_by(targets, self)); the earlier template took one target and one named object, and this API "
                   "has no per-target inspection check, so a list is not reduced to one target"),
        "explore_frontier": ("catalog explore_frontier names no region and succeeds on increased map coverage; the explore() "
                             "primitive needs a region id and there is no coverage measurement here, so no region is invented"),
    }

    def verification_problem(self, skill, params):
        if skill == "navigate_to" and not callable(getattr(self.ctx, "check_effect", None)):
            return "no measured arrival check from the adapter (ctx.check_effect near(target): Nav2 goal result + localisation)"
        return None

    def verify_skill(self, skill, params):
        if skill == "navigate_to":
            chk = getattr(self.ctx, "check_effect", None)
            if callable(chk):
                r = chk("near", params.get("target")) or {}
                return {"verified": r.get("verified"), "reason": r.get("reason"), "evidence": r.get("evidence", [])}
        return {"verified": None, "reason": f"no verifier for {skill}", "evidence": []}

    def examples(self) -> str:
        return """objects = ['customer', 'table']
# go to region_lounge
navigate_to('region_lounge')
objects = ['customer']
# go to table_3
navigate_to('table_3')"""

    @primitive("detect(concept) -> fresh front-camera measurement {'pos','cov','sigma','obs_id'}")
    def detect(self, concept):
        t = perceive(self.ctx, "detect", concept, ["front_d435i"], max_age_s=3.0, max_sigma_m=0.15)
        self.evidence.append(t.get("obs_id")); return t

    @primitive("navigate_to(goal_id): Nav2 goal to a memory entity or region id", actuates=True)
    def navigate_to(self, goal_id):
        self._execute("navigate_to", {"action": "navigate_to", "target": str(goal_id), "args": {}})
        return True

    @primitive("explore(region_id): one Nav2 frontier-exploration leg inside a region", actuates=True)
    def explore(self, region_id):
        self._execute("explore", {"action": "explore_frontier", "target": str(region_id), "args": {}})
        return True
