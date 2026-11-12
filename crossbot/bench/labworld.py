"""Synthetic multi-robot lab memory for retrieval benchmarks.

Simulates the 22 x 42 ft lab minute by minute. Three robots write what they observe into one memory graph
(the shared canvas): Go2 patrols (people, doors, floor/main-lab objects), xArm-7 sees the kitchenette counter, coffee
machine and tray, G1 sees what it handles and where it walks. Each world change is observed with probability p_obs,
so memory can be stale, as on a real robot. Queries are generated from the MEMORY (not the true world) with gold fact
ids, because retrieval is judged against what the robots stored.
Layout, names and rates are synthetic; this is a retrieval benchmark, not a model of the real lab.
"""
from __future__ import annotations
import random, time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from ..memory.graph import MemoryGraph

PLACES = {"main_lab": ["main lab", "lab floor"], "kitchenette": ["kitchen", "coffee corner"], "corridor": ["hallway"],
          "office": ["side office"], "meeting_area": ["meeting corner", "seating area"]}
FIXTURES = [("counter", "kitchenette", ["kitchen counter", "countertop"]), ("coffee_machine", "kitchenette", ["coffee maker", "espresso machine"]),
            ("cabinet_1", "kitchenette", ["left cabinet"]), ("cabinet_2", "kitchenette", ["middle cabinet"]), ("cabinet_3", "kitchenette", ["right cabinet"]),
            ("shelf", "main_lab", ["bookshelf"]), ("table_1", "main_lab", ["lab bench"]), ("table_2", "main_lab", ["workbench"]),
            ("table_3", "meeting_area", ["meeting table"]), ("table_4", "meeting_area", ["round table"]), ("desk", "office", ["office desk"])]
DOORS = [("main_door", "corridor", "main_lab", "pull", ["front door", "entrance door"]), ("kitchen_door", "main_lab", "kitchenette", "push", ["kitchenette door"]),
         ("office_door", "main_lab", "office", "push", ["side office door"])]
ITEMS = [("red mug", ["red cup", "coffee mug"]), ("blue mug", ["blue cup"]), ("white coffee cup", ["coffee cup", "cup of coffee"]),
         ("serving tray", ["tray"]), ("laptop", ["notebook computer", "computer"]), ("scissors", ["shears"]), ("water bottle", ["bottle"]),
         ("notebook", ["notepad"]), ("phone charger", ["charger"]), ("stapler", []), ("headphones", ["headset"]), ("tape measure", ["measuring tape"])]
COLORS = ["green", "yellow", "black", "orange", "purple", "grey", "pink", "brown", "silver", "teal"]
THINGS = ["marker", "box", "screwdriver", "cable", "folder", "book", "battery pack", "sensor", "gripper finger", "usb drive", "clamp", "wrench"]
PEOPLE = ["Alice", "Bob", "Chen", "Dana", "Eli", "Farah", "Gus", "Hana", "Ivan", "Jia", "Kofi", "Lena"]
SUPPORTS_BY_PLACE = {"kitchenette": ["counter", "cabinet_1", "cabinet_2", "cabinet_3"], "main_lab": ["shelf", "table_1", "table_2"],
                     "meeting_area": ["table_3", "table_4"], "office": ["desk"]}


@dataclass
class Query:
    qid: str
    qtype: str
    text: str
    gold: List[str]                       # fact ids that answer it (all needed for multi-hop types)
    versions: List[str] = field(default_factory=list)   # other versions of the same subject+predicate (temporal distractors)
    t: float = 0.0
    accept: List[str] = field(default_factory=list)     # also-correct evidence (counts for hit/MRR, not required for recall)


def day_at(h: int, m: int = 0) -> float:
    return time.mktime((2026, 11, 11, h, m, 0, 0, 0, -1))


def hhmm(t: float) -> str:
    return time.strftime("%H:%M", time.localtime(t))


class LabWorld:
    def __init__(self, seed: int = 0, minutes: int = 240, distractors: int = 40, people: int = 8, p_obs: float = 0.9, start=(9, 0)):
        self.rng = random.Random(seed)
        self.minutes, self.p_obs = minutes, p_obs
        self.t0 = day_at(*start)
        self.g = MemoryGraph()
        self.truth: Dict[str, Dict[str, Any]] = {}
        self.events: List[str] = []
        self.n_distractors, self.n_people = distractors, people
        self._ev = 0

    # ---------------- setup ----------------
    def build(self):
        g, t = self.g, self.t0
        for r, d in (("go2", "Unitree Go2 quadruped, explorer"), ("g1", "Unitree G1 humanoid, server"), ("xarm7_bimanual", "bimanual xArm-7 station, barista")):
            g.add_entity(r, "robot", r, [d], created_t=t)
        for p, al in PLACES.items():
            g.add_entity(p, "place", p.replace("_", " "), al, created_t=t)
        for f, place, al in FIXTURES:
            g.add_entity(f, "fixture", f.replace("_", " "), al, created_t=t)
            g.assert_fact(f, "located_in", place, t, observer="go2", confidence=0.95)
        for d, a, b, side, al in DOORS:
            g.add_entity(d, "door", d.replace("_", " "), al, {"opens": side}, created_t=t)
            g.assert_fact(d, "connects", a, t, observer="go2"); g.assert_fact(d, "connects", b, t, observer="go2")
            g.assert_fact(d, "door_state", "closed", t, observer="go2")
            self.truth[d] = {"state": "closed", "locked": d == "office_door"}
        self.seats = []
        for i in range(12):
            s = f"seat_{i + 1}"; place = "meeting_area" if i < 7 else "main_lab"
            g.add_entity(s, "fixture", f"chair {i + 1}", [f"seat {i + 1}"], created_t=t)
            g.assert_fact(s, "located_in", place, t, observer="go2"); self.seats.append(s)
        items = list(ITEMS) + [(f"{c} {th}", []) for c, th in self.rng.sample([(c, th) for c in COLORS for th in THINGS], self.n_distractors)]
        self.objects = []
        for i, (label, al) in enumerate(items):
            oid = label.replace(" ", "_").replace("'", "")
            g.add_entity(oid, "object", label, al, created_t=t); self.objects.append(oid)
            sup = self.rng.choice(sum(SUPPORTS_BY_PLACE.values(), []))
            self._place_obj(oid, sup, t, force_obs=True)
        self.people = self.rng.sample(PEOPLE, self.n_people)
        for p in self.people:
            g.add_entity(p.lower(), "person", p, [f"{p}'s"], created_t=t)
            self.truth[p.lower()] = {"seat": None}

    def _observer_for(self, sup: str) -> str:
        if sup in ("counter", "coffee_machine", "serving_tray"):
            return "xarm7_bimanual"
        return self.rng.choice(["go2", "go2", "g1"])

    def _place_obj(self, oid: str, sup: str, t: float, force_obs: bool = False, observer: Optional[str] = None):
        pred = "inside" if sup.startswith("cabinet") else "on"
        self.truth.setdefault(oid, {})["support"] = sup
        if force_obs or self.rng.random() < self.p_obs:
            self.g.assert_fact(oid, pred, sup, t, observer=observer or self._observer_for(sup), confidence=round(self.rng.uniform(0.7, 0.98), 2))

    def _event(self, robot: str, label: str, target: str, outcome: str, t: float, evidence: Optional[List[str]] = None) -> str:
        self._ev += 1
        e = f"ev{self._ev}"
        self.g.add_entity(e, "event", f"{label} at {hhmm(t)}", [label], {"robot": robot, "outcome": outcome}, created_t=t)
        self.g.assert_fact(robot, "did", e, t, observer=robot, source="interaction", evidence=evidence or [f"kf_{e}"])
        self.g.assert_fact(e, "target", target, t, observer=robot, source="interaction")
        self.g.assert_fact(e, "outcome", outcome, t, observer=robot, source="interaction")
        prev = [x for x in self.events if self.g.entities[x].attrs.get("robot") == robot]
        if prev:
            self.g.assert_fact(prev[-1], "next", e, t, observer=robot, source="interaction")
        self.events.append(e)
        return e

    # ---------------- simulation ----------------
    def run(self) -> MemoryGraph:
        self.build()
        rng, g = self.rng, self.g
        for m in range(1, self.minutes + 1):
            t = self.t0 + 60 * m
            if rng.random() < 0.35:                                   # an object moves
                oid = rng.choice(self.objects)
                if oid not in ("serving_tray", "white_coffee_cup"):
                    self._place_obj(oid, rng.choice(sum(SUPPORTS_BY_PLACE.values(), [])), t)
            if rng.random() < 0.12:                                   # people come, move, leave
                p = rng.choice(self.people).lower(); free = [s for s in self.seats if s not in {v.get("seat") for v in self.truth.values()}]
                if self.truth[p]["seat"] is None or rng.random() < 0.6:
                    s = rng.choice(free); self.truth[p]["seat"] = s
                    if rng.random() < self.p_obs:
                        g.assert_fact(p, "sitting_at", s, t, observer="go2", confidence=round(rng.uniform(0.75, 0.97), 2))
                else:
                    self.truth[p]["seat"] = None
                    if rng.random() < self.p_obs:
                        g.assert_fact(p, "located_in", "corridor", t, observer="go2", confidence=0.85)
            if rng.random() < 0.08:                                   # doors open/close
                d = rng.choice(["main_door", "kitchen_door"]); new = "open" if self.truth[d]["state"] == "closed" else "closed"
                self.truth[d]["state"] = new
                if rng.random() < self.p_obs:
                    g.assert_fact(d, "door_state", new, t, observer=rng.choice(["go2", "g1"]))
            if m % 30 == 0:                                           # coffee service cycle
                self._coffee_cycle(t)
            if m % 45 == 15:                                          # cabinet inspection by the xArm? no: by G1 (xArm cannot reach cabinets)
                cab = rng.choice(["cabinet_1", "cabinet_2", "cabinet_3"])
                inside = sorted(g.entities[o].label for o, v in self.truth.items() if isinstance(v, dict) and v.get("support") == cab)
                e = self._event("g1", f"g1 opened and inspected {cab.replace('_', ' ')}", cab, "success", t)
                g.assert_fact(cab, "contents", ", ".join(inside) if inside else "empty", t, observer="g1", source="interaction", evidence=[f"kf_{e}"])
            if m == int(self.minutes * 0.4):                          # G1 discovers the locked office door
                e = self._event("g1", "g1 tried to pull open the office door", "office_door", "no motion despite firm contact", t)
                g.assert_fact("office_door", "open_attempt", "no_motion_despite_contact", t, observer="g1", source="interaction", scope="body", body="g1",
                              capability_context={"applied_force_n": 45, "max_pull_force_n": 40}, evidence=[f"kf_{e}"])
                g.assert_fact("office_door", "locked", True, t + 1, observer="canvas", source="promotion", confidence=0.9)
        return g

    def _coffee_cycle(self, t: float):
        g = self.g
        e1 = self._event("xarm7_bimanual", "xarm7 brewed coffee with the coffee machine", "coffee_machine", "success", t)
        self._place_obj("white_coffee_cup", "coffee_machine", t, force_obs=True, observer="xarm7_bimanual")
        self._place_obj("serving_tray", "counter", t, force_obs=True, observer="xarm7_bimanual")
        e2 = self._event("xarm7_bimanual", "xarm7 placed the coffee cup on the serving tray", "serving_tray", "success", t + 60)
        g.assert_fact("white_coffee_cup", "on", "serving_tray", t + 60, observer="xarm7_bimanual", source="interaction", evidence=[f"kf_{e2}"])
        e3 = self._event("g1", "g1 picked up the serving tray", "serving_tray", "success", t + 120)
        g.assert_fact("serving_tray", "held_by", "g1", t + 120, observer="g1", source="interaction")
        seated = [p for p in self.people if self.truth[p.lower()]["seat"]]
        if seated:
            p = self.rng.choice(seated).lower(); seat = self.truth[p]["seat"]
            table = "table_3" if self.seats.index(seat) < 7 else "table_1"
            e4 = self._event("g1", f"g1 delivered the tray to {self.g.entities[p].label}", table, "success", t + 240)
            g.assert_fact("serving_tray", "on", table, t + 240, observer="g1", source="interaction", evidence=[f"kf_{e4}"])
            self.truth["serving_tray"]["support"] = table

    # ---------------- queries ----------------
    def queries(self, per_type: int = 20, seed: int = 0) -> List[Query]:
        rng, g = random.Random(seed + 7), self.g
        t_end = self.t0 + 60 * self.minutes + 300
        Q: List[Query] = []
        alias = lambda e: rng.choice([g.entities[e].label] + g.entities[e].aliases) if g.entities[e].aliases else g.entities[e].label
        loc_preds = {"on", "inside", "located_in", "held_by", "sitting_at"}

        def versions(subj, gold_id):
            return [f.id for f in g.facts_of(subj, include_incoming=False) if f.predicate in loc_preds and f.id != gold_id]

        objs = [o for o in self.objects if len([f for f in g.facts_of(o, include_incoming=False) if f.predicate in loc_preds]) >= 2]
        for o in rng.sample(objs, min(per_type, len(objs))):
            cur = next(f for f in sorted(g.facts_of(o, include_incoming=False), key=lambda f: -f.valid_from) if f.predicate in loc_preds and f.valid_to is None)
            Q.append(Query(f"cur_{o}", "current_location", rng.choice(["Where is the {a} right now?", "Where can I find the {a}?", "Where's the {a} at the moment?"]).format(a=alias(o)), [cur.id], versions(o, cur.id), t_end))
            hist = [f for f in g.history(o, cur.predicate) + [f for p in loc_preds - {cur.predicate} for f in g.history(o, p)] if f.valid_to is not None]
            if hist:
                prev = max(hist, key=lambda f: f.valid_to)
                Q.append(Query(f"prev_{o}", "previous_location", f"Where was the {alias(o)} before it was moved last?", [prev.id], versions(o, prev.id), t_end))
                mid = prev.valid_from + (prev.valid_to - prev.valid_from) / 2
                if prev.valid_to - prev.valid_from >= 120:
                    Q.append(Query(f"asof_{o}", "as_of_location", f"Where was the {alias(o)} at {hhmm(mid)}?", [prev.id], versions(o, prev.id), t_end))
            chain = g.place_chain(o, t_end)
            if len(chain) >= 2:
                Q.append(Query(f"room_{o}", "multi_hop_room", f"Which room is the {alias(o)} in?", [f.id for f in chain], versions(o, chain[0].id), t_end))
        for p in [x.lower() for x in self.people]:
            cur = g.current(p, "sitting_at", t_end) or g.current(p, "located_in", t_end)
            if cur is not None:
                chain = g.place_chain(p, t_end)
                Q.append(Query(f"person_{p}", "person_location", rng.choice(["Where is {n} sitting?", "Where is {n} now?", "Which seat is {n} in?"]).format(n=g.entities[p].label), [cur.id], versions(p, cur.id), t_end))
                if len(chain) >= 2:
                    Q.append(Query(f"personroom_{p}", "multi_hop_room", f"Which part of the lab is {g.entities[p].label} in?", [f.id for f in chain], versions(p, cur.id), t_end))
        for d, *_ in DOORS:
            st = g.current(d, "door_state", t_end)
            gold = [st.id] + ([g.current(d, "locked", t_end).id] if g.current(d, "locked", t_end) else [])
            ver = [f.id for f in g.history(d, "door_state") if f.id != st.id]
            Q.append(Query(f"door_{d}", "door_state", f"Can a robot get through the {alias(d)} right now?", gold, ver, t_end))
        for c in ("cabinet_1", "cabinet_2", "cabinet_3"):
            cf = g.current(c, "contents", t_end)
            if cf is not None:
                inside_now = [f.id for f in g.facts_of(c, t=t_end) if f.predicate == "inside" and f.obj == c]
                Q.append(Query(f"contents_{c}", "contents", f"What is inside the {alias(c)}?", [cf.id], [f.id for f in g.history(c, "contents") if f.id != cf.id], t_end, accept=inside_now))
        att = [f for f in g.facts.values() if f.predicate == "open_attempt"]
        for f in att:
            Q.append(Query(f"cap_{f.subject}", "capability", f"Has any robot already tried to open the {alias(f.subject)}, and what happened?", [f.id], [], t_end))
        brews = [e for e in self.events if "brewed coffee" in g.entities[e].label]
        for e in rng.sample(brews, min(per_type // 2, len(brews))):
            nxt = g.current(e, "next")
            if nxt is not None:
                did = next(f for f in g.facts_of(nxt.obj) if f.predicate == "did")
                Q.append(Query(f"after_{e}", "event_order", f"What did the xArm do right after it brewed coffee at {hhmm(g.entities[e].created_t)}?", [did.id], [], t_end, accept=[nxt.id]))
        return Q
