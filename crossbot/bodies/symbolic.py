"""Symbolic lab backend for tests and logic checks (no physics, no images). Each robot sees only its region and
can only change the world through its own primitives. This verifies memory flow and coordination logic; it says
nothing about physical capability."""
from __future__ import annotations
from typing import Any, Dict, List


class SymbolicLab:
    def __init__(self):
        self.places = {"main_lab": "main lab", "kitchenette": "kitchenette", "meeting_area": "meeting area", "corridor": "corridor"}
        self.fixtures = {"counter": "kitchenette", "coffee_machine": "kitchenette", "table_3": "meeting_area", "table_1": "main_lab",
                         "seat_3": "meeting_area", "seat_8": "main_lab"}
        self.loc: Dict[str, str] = {"serving_tray": "counter", "white_coffee_cup": "cabinet"}
        self.people = {"alice": "seat_3", "bob": "seat_8"}
        self.doors = {"kitchen_door": "open", "office_door": "closed"}
        self.robot_at = {"go2": "main_lab", "g1": "main_lab", "xarm7_bimanual": "kitchenette"}
        self.held: Dict[str, str] = {}
        self.near: Dict[str, str] = {}

    def entities(self) -> List[Dict[str, Any]]:
        E = [dict(id=k, type="place", label=v) for k, v in self.places.items()]
        E += [dict(id=k, type="fixture", label=k.replace("_", " ")) for k in self.fixtures]
        E += [dict(id="cabinet", type="fixture", label="cabinet"), dict(id="serving_tray", type="object", label="serving tray", aliases=["tray"]),
              dict(id="white_coffee_cup", type="object", label="white coffee cup", aliases=["coffee", "coffee cup"])]
        E += [dict(id=p, type="person", label=p.capitalize()) for p in self.people]
        E += [dict(id=d, type="door", label=d.replace("_", " ")) for d in self.doors]
        E += [dict(id=r, type="robot", label=r) for r in self.robot_at]
        return E

    def observe(self, robot: str) -> Dict[str, Any]:
        facts = [dict(subject=f, predicate="located_in", obj=p) for f, p in self.fixtures.items()]
        facts.append(dict(subject=robot, predicate="located_in", obj=self.robot_at[robot]))       # own pose (localization)
        if robot in self.near:
            facts.append(dict(subject=robot, predicate="near", obj=self.near[robot]))
        if robot in ("go2", "g1"):                          # which table serves which seat (seen by any mobile robot)
            facts += [dict(subject="table_3", predicate="near", obj="seat_3"), dict(subject="table_1", predicate="near", obj="seat_8")]
        if robot == "go2":                                  # explorer: people and doors everywhere it patrols
            facts += [dict(subject=p, predicate="sitting_at", obj=s) for p, s in self.people.items()]
            facts += [dict(subject=d, predicate="door_state", obj=st) for d, st in self.doors.items()]
        if robot == "xarm7_bimanual":                       # fixed station: only the counter area
            facts += [dict(subject=o, predicate="inside" if sup == "cabinet" else "on", obj=sup) for o, sup in self.loc.items() if sup in ("counter", "coffee_machine", "serving_tray")]
        if robot == "g1":
            facts += [dict(subject=o, predicate="on", obj=sup) for o, sup in self.loc.items() if self.fixtures.get(sup) == self.robot_at["g1"] or sup == "serving_tray"]
        return {"entities": self.entities(), "facts": facts}

    def execute(self, robot: str, step: Dict[str, Any]) -> Dict[str, Any]:
        a, tgt, args = step.get("action"), step.get("target"), step.get("args") or {}
        fx: List[Dict[str, Any]] = []
        ok, why = True, None
        if robot == "xarm7_bimanual" and a == "press" and tgt == "coffee_machine":
            self.loc["white_coffee_cup"] = "coffee_machine"; fx.append(dict(subject="white_coffee_cup", predicate="on", obj="coffee_machine"))
        elif robot == "xarm7_bimanual" and a == "place" and tgt == "serving_tray":
            if self.loc.get("white_coffee_cup") != "coffee_machine":
                ok, why = False, "cup not at coffee machine"
            else:
                self.loc["white_coffee_cup"] = "serving_tray"; fx.append(dict(subject="white_coffee_cup", predicate="on", obj="serving_tray"))
        elif a == "move_to" and robot in ("g1", "go2"):
            dest = tgt if tgt in self.places else self.fixtures.get(tgt, self.people.get(tgt) and self.fixtures.get(self.people[tgt]))
            if dest is None and tgt in self.loc:            # an object: go to the fixture it rests on
                sup = self.loc[tgt]; dest = self.fixtures.get(sup); tgt = sup if dest else tgt
            ok = dest is not None; self.robot_at[robot] = dest or self.robot_at[robot]; why = None if ok else f"unknown destination {tgt}"
            if ok:
                self.near[robot] = tgt if tgt not in self.places else None
                if self.near[robot] is None: self.near.pop(robot)
                fx.append(dict(subject=robot, predicate="located_in", obj=self.robot_at[robot]))
                if robot in self.near: fx.append(dict(subject=robot, predicate="near", obj=self.near[robot]))
        elif robot == "g1" and a == "carry_tray":
            if self.fixtures.get(self.loc["serving_tray"]) != self.robot_at["g1"] or self.near.get("g1") not in (self.loc["serving_tray"], "serving_tray"):
                ok, why = False, "tray not within reach"
            else:
                self.held["g1"] = "serving_tray"; self.loc["serving_tray"] = "g1"; fx.append(dict(subject="serving_tray", predicate="held_by", obj="g1"))
        elif robot == "g1" and a == "place":
            if tgt in self.people:                          # "place it for Alice": the table next to her seat
                tgt = {"seat_3": "table_3", "seat_8": "table_1"}.get(self.people[tgt], tgt)
            if self.held.get("g1") != "serving_tray" or self.fixtures.get(tgt) != self.robot_at["g1"]:
                ok, why = False, "not holding tray or target not here"
            else:
                self.held.pop("g1"); self.loc["serving_tray"] = tgt; fx.append(dict(subject="serving_tray", predicate="on", obj=tgt))
        elif a in ("explore_frontier", "inspect"):
            pass
        else:
            ok, why = False, f"{a} not available to {robot} in the symbolic lab"
        return {"success": ok, "failure_reason": why, "facts": fx, "evidence": []}
