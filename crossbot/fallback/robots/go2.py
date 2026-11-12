"""Fallback API for the Unitree Go2: navigation and exploration through Nav2 only.

No locomotion changes: the body below the ActuatorGate is the stock controller (hardware) or the labelled simulation
surrogate. Programs may only send Nav2 goals to memory entities/regions and request frontier exploration.
"""
from __future__ import annotations

from ..api import RobotAPI, primitive
from ..perception import perceive


class Go2API(RobotAPI):
    robot_label = "Unitree Go2 quadruped (front D435i, L1 lidar), navigation only"
    skills = {"navigate_to": "go to {target}", "survey": "survey {target} and look for {object}", "explore_frontier": "explore {target}"}

    def examples(self) -> str:
        return """objects = ['customer', 'table']
# go to region_lounge
navigate_to('region_lounge')
objects = ['customer']
# survey region_lounge and look for customer
navigate_to('region_lounge')
look = detect('customer')
say(f"customer at {look['pos']}")"""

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
