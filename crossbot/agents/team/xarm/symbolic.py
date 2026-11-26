"""Privileged symbolic adapter. No physical collision or grasp assurance is claimed."""
from time import time
from crossbot.core.world import SymbolicWorld
from .station import Arm, audit, evaluate, expected_effects


class SymbolicStation:
    def __init__(self, world: SymbolicWorld, robot: str):
        self.world, self.robot = world, robot
        self.occupied = {arm: None for arm, _, _ in world.R[robot]["arm_bases"]}
        self.arms = {arm: Arm(origin, spec.reach_m, spec.payload_kg)
                     for arm, origin, spec in world.R[robot]["arm_bases"]}

    def observe(self):
        obs = self.world.observe(self.robot, delta=False)
        stamp = time()
        facts = [{**f, "stamp": stamp, "source": "privileged_sim", "provenance": "SymbolicWorld full observation"}
                 for f in obs["facts"]]
        return obs["entities"], facts

    def snapshot(self):
        entities, rows = self.observe()
        attrs = {row["id"]: row.get("attrs", {}) for row in entities}
        points = {entity: self.world.reach_point(entity) for entity in attrs if entity in self.world.E}
        facts = {(f["subject"], f["predicate"], f["obj"]) for f in rows if isinstance(f["obj"], str)}
        return attrs, points, facts

    def activation(self, device):
        """Find rules conditioned on this device's activation, then bind other conditions.

        Do not rely on sticky historic device state to bypass the other conditions.
        """
        effects, unmatched = set(), []
        for name, before, after in self.world.rules:
            trigger = (False, "state", device, "activated")
            if trigger not in before:
                continue
            bindings = list(self.world._match([atom for atom in before if atom != trigger], {}))
            if not bindings:
                unmatched.append(name)
            for env in bindings:
                for neg, pred, subject, obj in after:
                    subject, obj = env.get(subject, subject), env.get(obj, obj or "true")
                    if not neg and not subject.startswith("?") and not obj.startswith("?"):
                        effects.add((subject, pred, obj))
        return unmatched, effects

    def guard(self, step, *, lease_ok, stopped):
        attrs, points, facts = self.snapshot()
        return evaluate(step, arms=self.arms, points=points, facts=facts, attrs=attrs,
                        occupied=self.occupied, lease_ok=lease_ok, stopped=stopped,
                        clearance=lambda _: True,  # SymbolicWorld does not model swept collisions.
                        press_requirements=lambda device: not self.activation(device)[0],
                        placement_ok=lambda obj, target: self.world.supports(target, obj).ok and not any(
                            s != obj and p == "on" and o == target for s, p, o in facts))

    def execute_checked(self, step, *, lease_check, stop_check):
        """One call; check fencing and stop both at entry and immediately before dispatch."""
        vetoes = self.guard(step, lease_ok=lease_check(), stopped=stop_check())
        if vetoes or not lease_check() or stop_check():
            return {"executed": False, "vetoes": vetoes or ["lease or stop state changed"]}
        skill, params, arm = step["skill"], step["params"], step["arm"]
        expected = expected_effects(skill, params, self.robot)
        if skill == "press":
            expected |= self.activation(params["device"])[1]
        started = time()
        result = {"success": True} if skill == "look" else self.world.execute(
            self.robot, {"action": skill, "args": params})
        _, observation = self.observe()
        checked = audit(expected, observation, command_started=started,
                        allowed_sources={"privileged_sim"}, result_ok=result["success"])
        if skill in {"pick", "place"} and checked["ok"]:
            self.occupied[arm] = params["object"] if skill == "pick" else None
        return {"executed": True, "result": result, "audit": checked,
                "requires_reconciliation": skill in {"pick", "place"} and not checked["ok"]}
