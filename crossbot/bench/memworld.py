"""Memory-strategy benchmark world for paper strategies S1 (memory ablation) and S2 (keep source vs rewrite,
evidence-gated writes, routine reversal). Docs: docs/strategies/S1.md, docs/strategies/S2.md.

Unlike crossbot/bench/labworld.py (unchanged; the S0 retrieval benchmark), this world first produces a fixed LOG of what
the robots' sensors and bodies report, plus the TRUE world timeline. Every memory condition replays the SAME log through
the real memory code, with components switched on or off:

  * perception observations -> MemoryGraph.assert_fact (source perception, evidence = source-frame / keyframe ids);
  * robot actions -> record_interaction(), the same sequence as crossbot.agent.graph.Agent.analyze at main 1e24017
    (tests/test_strategy_mem.py checks they write identical memory); with the analyzer ON the scripted VLM output goes
    through crossbot.memory.analyzer.apply_analysis, with it OFF the body's own success report is used;
  * keyframes -> crossbot.memory.keyframes.KeyframeBank (blank frames are filtered by its own check) and become keyframe
    entities with `depicts` facts (their caption is the text a VLM reads);
  * 'locked' -> crossbot.memory.canvas.SharedCanvas._promote_locked (the canvas promotion rule);
  * S2: crossbot.memory.write_gate.EvidenceGate, MemoryGraph(write_mode='rewrite'), crossbot.memory.routines.

Queries are generated from the TRUE world at the end of the day and judged by CONTENT (a fact is correct evidence when it
states the true answer), so conditions with different memories get the same questions. Everything here is synthetic:
the scripted analyzer stands for a VLM that is right with probability 1 - vlm_error, keyframes have captions instead of
pixels (images are tiny random arrays only so KeyframeBank's blank-frame filter runs), and all rates are assumptions
stated in WorldParams. It is a memory benchmark, not a model of the real lab.
"""
from __future__ import annotations
import random, time
from collections import Counter
from dataclasses import dataclass, field, asdict
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from .labworld import PLACES, FIXTURES, DOORS, ITEMS, COLORS, THINGS, PEOPLE, SUPPORTS_BY_PLACE, day_at, hhmm
from ..memory.graph import MemoryGraph, LOCATION
from ..memory import analyzer as A
from ..memory.canvas import SharedCanvas
from ..memory.keyframes import KeyframeBank
from ..memory.schema import Keyframe
from ..memory.write_gate import EvidenceGate
from ..memory.routines import RoutineConsolidator

LOC = set(LOCATION)
ALL_SUPPORTS = sum(SUPPORTS_BY_PLACE.values(), [])
DETAILS = ["has a chipped handle", "has a yellow sticker labelled LAB-3", "is cracked along one side", "has a dried coffee stain",
           "has a name tag reading Kofi", "has a blinking blue LED", "has a torn corner", "is wrapped in red tape",
           "has a QR code label", "has a dent near the top", "has a smiley-face sticker", "has a broken clip"]
# agent.graph.MANIPULATION at 1e24017 (the analyzer only runs for these actions)
MANIPULATION = {"pick", "place", "press", "open_door", "carry_tray", "handover", "swipe_left", "swipe_right"}


# ------------------------------------------------------------------ configuration
@dataclass
class MemoryConfig:
    """One memory condition. Defaults = the full system as on main (append-only temporal memory, no gate, no routines)."""
    name: str
    analyzer: bool = True              # S1: MessyMem interaction analyzer (VLM) writes outcomes, effects, contents, attempts
    keyframes: bool = True             # S1: keyframe bank + keyframe entities linked to what they depict
    write_mode: str = "append"         # S2: append (keep source frames + history) | rewrite (overwrite in place)
    gate: str = "off"                  # S2: off | evidence (crossbot.memory.write_gate.EvidenceGate)
    routines: str = "none"             # S2: none | frozen | cumulative | windowed (crossbot.memory.routines)
    gate_min_confidence: float = 0.6
    routine_window: int = 5
    routine_reverse_votes: int = 3
    consolidate_every_min: int = 15


CONDITIONS: Dict[str, MemoryConfig] = {
    "S1_scene_graph": MemoryConfig("S1_scene_graph", analyzer=False, keyframes=False),
    "S1_analyzer": MemoryConfig("S1_analyzer", analyzer=True, keyframes=False),
    "S1_keyframes": MemoryConfig("S1_keyframes", analyzer=False, keyframes=True),
    "S1_full": MemoryConfig("S1_full", analyzer=True, keyframes=True),
    "S2_append_open": MemoryConfig("S2_append_open", gate="off", routines="windowed"),
    "S2_append_gated": MemoryConfig("S2_append_gated", gate="evidence", routines="windowed"),
    "S2_rewrite_open": MemoryConfig("S2_rewrite_open", write_mode="rewrite", gate="off", routines="windowed"),
    "S2_rewrite_gated": MemoryConfig("S2_rewrite_gated", write_mode="rewrite", gate="evidence", routines="windowed"),
    "S2_routine_none": MemoryConfig("S2_routine_none", gate="evidence", routines="none"),
    "S2_routine_frozen": MemoryConfig("S2_routine_frozen", gate="evidence", routines="frozen"),
    "S2_routine_cumulative": MemoryConfig("S2_routine_cumulative", gate="evidence", routines="cumulative"),
}


@dataclass
class WorldParams:
    seed: int = 0
    minutes: int = 240
    distractors: int = 40
    people: int = 8
    p_obs: float = 0.9                 # a world change is observed by perception with this probability
    p_success: float = 0.85            # true success rate of place / pick / deliver
    p_silent: float = 0.5              # a failed action is still REPORTED as success by the body (no effect measurement)
    vlm_error: float = 0.05            # the scripted analyzer judges an interaction wrongly
    kf_blank: float = 0.1              # a perception keyframe is blank (filtered by KeyframeBank)
    n_details: int = 12                # objects with a visual detail only a keyframe shows
    # S2 noise and routines (0 / False in the S1 world)
    misdetect_rate: float = 0.0        # per minute: a wrong location seen by perception (with evidence, low confidence)
    inference_rate: float = 0.0        # per minute: an unverified claim (planner/LLM inference, no evidence)
    low_conf_frac: float = 0.0         # share of TRUE observations made with low confidence (far / partial views)
    routines: bool = False             # people have habitual seats, some objects a home; half of them switch mid-run
    n_routine_objects: int = 8
    switch_frac: float = 0.5
    p_habit: float = 0.75              # a routine subject goes to its routine place with this probability


# ------------------------------------------------------------------ the interaction write path (mirrors Agent.analyze)
def record_interaction(local: MemoryGraph, manifest, action: Dict[str, Any], result: Dict[str, Any], t: float,
                       analysis: Optional[Dict[str, Any]], analyze_with_vlm: bool, last_event: Optional[str], step: int = 0) -> Tuple[Dict, str]:
    """Same memory writes, in the same order, as crossbot.agent.graph.Agent.analyze for an unprivileged body (source
    'interaction'), with the VLM call replaced by `analysis` (the analyzer's JSON). Returns (history entry, event id).
    Integration (thesis-system): follows analyze's provenance rules after #11 (body-reported facts keep their own source,
    else 'interaction') and the survey list-target guard; for facts without a source the writes equal main 1e24017."""
    a, r = action, result or {}
    for e in r.get("entities", []):
        local.add_entity(**e)
    if analyze_with_vlm and a.get("action") in MANIPULATION and r.get("frames"):
        entry = A.apply_analysis(local, analysis, manifest, a["action"], a.get("target"), t, r.get("force_n"), r.get("evidence"))
    else:
        entry = {"action": a["action"], "target": a.get("target"), "success": bool(r.get("success")), "failure_reason": r.get("failure_reason"), "t": t}
    for f in r.get("facts", []):
        local.assert_fact(**{**f, "t": f.get("t", t), "observer": manifest.robot, "source": f.get("source") or "interaction"})
    ev = f"ev_{manifest.robot}_{int(t * 1000)}_{step}"
    label = f"{manifest.robot} {a['action']} {a.get('target') or ''}".strip() + f" at {time.strftime('%H:%M', time.localtime(t))}"
    local.add_entity(ev, "event", label, [a["action"]], {"robot": manifest.robot, "outcome": "success" if entry["success"] else "failed"}, t)
    local.assert_fact(manifest.robot, "did", ev, t, observer=manifest.robot, source="interaction", evidence=r.get("evidence", []))
    if isinstance(a.get("target"), str) and a["target"] in local.entities:   # survey's first param is a list
        local.assert_fact(ev, "target", a["target"], t, observer=manifest.robot, source="interaction")
    local.assert_fact(ev, "outcome", "success" if entry["success"] else (entry.get("failure_reason") or "failed"), t, observer=manifest.robot, source="interaction")
    if last_event:
        local.assert_fact(last_event, "next", ev, t, observer=manifest.robot, source="interaction")
    return entry, ev


def bench_manifests() -> Dict[str, Any]:
    from ..robots.manifests import MANIFESTS
    return {"go2": MANIFESTS["go2"], "g1": MANIFESTS["g1"], "xarm7_bimanual": MANIFESTS["xarm7_bimanual"]}


# ------------------------------------------------------------------ queries
@dataclass
class MQuery:
    qid: str
    qtype: str
    text: str
    gold: Dict[str, Any]               # content spec, judged by correct()/wrong_version()/read()
    t: float = 0.0


def _contents_set(v) -> frozenset:
    if not isinstance(v, str) or v == "empty":
        return frozenset()
    return frozenset(x.strip() for x in v.split(",") if x.strip())


# ------------------------------------------------------------------ the world
class MemLabWorld:
    def __init__(self, params: WorldParams):
        self.p = params
        self.rng = random.Random(params.seed)
        self.t0 = day_at(9, 0)
        self.t_end = self.t0 + 60 * params.minutes + 300
        self.log: List[Dict[str, Any]] = []
        self.loc_truth: Dict[str, List[Tuple[float, str]]] = {}
        self.door_truth: Dict[str, List[Tuple[float, str]]] = {}
        self.locked = {"office_door": True}
        self.inspections: List[Dict[str, Any]] = []
        self.actions: List[Dict[str, Any]] = []
        self.routine: Dict[str, List[Tuple[float, str]]] = {}
        self.routine_pred: Dict[str, Tuple[str, ...]] = {}
        self.switch_t: Optional[float] = None
        self._n = 0
        self._last_ev: Dict[str, Optional[float]] = {}

    # ---- helpers
    def _id(self, prefix: str) -> str:
        self._n += 1
        return f"{prefix}{self._n}"

    def where(self, s: str, t: float) -> Optional[str]:
        best = None
        for i, (ts, v) in enumerate(self.loc_truth.get(s, [])):
            if ts <= t and (best is None or (ts, i) >= best[0]):
                best = ((ts, i), v)
        return best[1] if best else None

    def timeline(self, s: str) -> List[Tuple[float, str]]:
        """True location changes of s in time order (consecutive repeats removed)."""
        out: List[Tuple[float, str]] = []
        for ts, v in sorted(enumerate(self.loc_truth.get(s, [])), key=lambda x: (x[1][0], x[0])):
            if not out or out[-1][1] != v[1]:
                out.append(v)
        return out

    def _set_loc(self, s: str, v: str, t: float):
        self.loc_truth.setdefault(s, []).append((t, v))

    def _pred_for(self, s: str, v: str) -> str:
        if s in self.people_ids:
            return "sitting_at" if v.startswith("seat_") else "located_in"
        return "inside" if v.startswith("cabinet") else ("held_by" if v in ("g1", "go2", "xarm7_bimanual") else "on")

    def _observer_for(self, sup: str) -> str:
        if sup in ("counter", "coffee_machine", "serving_tray"):
            return "xarm7_bimanual"
        return self.rng.choice(["go2", "go2", "g1"])

    def _caption(self, robot: str, t: float, s: str, v: str) -> str:
        lab = self.labels.get(s, s.replace("_", " "))
        det = f" ({self.details[s]})" if s in self.details else ""
        return f"photo by {robot} at {hhmm(t)}: {lab}{det} {self._pred_for(s, v).replace('_', ' ')} {self.labels.get(v, v.replace('_', ' '))}"

    def _observe(self, s: str, v: str, t: float, observer: Optional[str] = None, true: bool = True, conf: Optional[float] = None,
                 force: bool = False):
        """Perception sees s at v (true or a misdetection): one observation record + its perception keyframe."""
        if not force and true and self.rng.random() >= self.p.p_obs:
            return
        observer = observer or (self._observer_for(v) if s not in self.people_ids else "go2")
        if conf is None:
            low = true and self.p.low_conf_frac > 0 and self.rng.random() < self.p.low_conf_frac
            conf = round(self.rng.uniform(0.35, 0.55), 2) if low else round(self.rng.uniform(0.7, 0.98), 2)
        obs_id, kf_id = self._id("obs"), self._id("kf")
        self.log.append({"k": "kf", "t": t, "frame_id": kf_id, "robot": observer, "camera": f"{observer}_head", "trigger": "scene_graph_delta",
                         "nodes": [s, v], "caption": self._caption(observer, t, s, v), "blank": self.rng.random() < self.p.kf_blank,
                         "content": {"kind": "perception", "s": s, "v": v if true else self.where(s, t), "t": t, "detail": self.details.get(s)}})
        self.log.append({"k": "obs", "t": t, "obs_id": obs_id, "kf": kf_id, "observer": observer, "s": s, "p": self._pred_for(s, v), "o": v,
                         "conf": conf, "true": true})

    # ---- setup
    def build(self):
        rng, t = self.rng, self.t0
        ents = []
        for r, desc in (("go2", "Unitree Go2 quadruped, explorer"), ("g1", "Unitree G1 humanoid, server"), ("xarm7_bimanual", "bimanual xArm-7 station, barista")):
            ents.append((r, "robot", r, [desc], {}))
        for p, al in PLACES.items():
            ents.append((p, "place", p.replace("_", " "), al, {}))
        for f, place, al in FIXTURES:
            ents.append((f, "fixture", f.replace("_", " "), al, {}))
        for dd, a, b, side, al in DOORS:
            ents.append((dd, "door", dd.replace("_", " "), al, {"opens": side}))
        self.seats = [f"seat_{i + 1}" for i in range(12)]
        for i, s in enumerate(self.seats):
            ents.append((s, "fixture", f"chair {i + 1}", [f"seat {i + 1}"], {}))
        items = list(ITEMS) + [(f"{c} {th}", []) for c, th in rng.sample([(c, th) for c in COLORS for th in THINGS], self.p.distractors)]
        self.objects = []
        for label, al in items:
            oid = label.replace(" ", "_").replace("'", "")
            ents.append((oid, "object", label, al, {})); self.objects.append(oid)
        self.people = rng.sample(PEOPLE, self.p.people)
        self.people_ids = [x.lower() for x in self.people]
        for pp in self.people:
            ents.append((pp.lower(), "person", pp, [f"{pp}'s"], {}))
        self.labels = {e[0]: e[2] for e in ents}
        for e in ents:
            self.log.append({"k": "entity", "t": t, "id": e[0], "type": e[1], "label": e[2], "aliases": e[3], "attrs": e[4]})
        # static scene graph (seen by go2 at the start): fixtures in rooms, doors, seats
        for f, place, _ in FIXTURES:
            self.log.append({"k": "static", "t": t, "s": f, "p": "located_in", "o": place, "observer": "go2"})
        for dd, a, b, _, _ in DOORS:
            self.log.append({"k": "static", "t": t, "s": dd, "p": "connects", "o": a, "observer": "go2"})
            self.log.append({"k": "static", "t": t, "s": dd, "p": "connects", "o": b, "observer": "go2"})
            self.log.append({"k": "static", "t": t, "s": dd, "p": "door_state", "o": "closed", "observer": "go2"})
            self.door_truth[dd] = [(t, "closed")]
        self.log.append({"k": "static", "t": t, "s": "office_door", "p": "open_force_n", "o": 30, "observer": "go2", "source": "layout"})
        for i, s in enumerate(self.seats):
            self.log.append({"k": "static", "t": t, "s": s, "p": "located_in", "o": "meeting_area" if i < 7 else "main_lab", "observer": "go2"})
        self.details = {o: d for o, d in zip(rng.sample([o for o in self.objects if o not in ("serving_tray", "white_coffee_cup")], self.p.n_details), DETAILS)}
        for o in self.objects:
            sup = rng.choice(ALL_SUPPORTS)
            self._set_loc(o, sup, t); self._observe(o, sup, t, force=True)
        for pid in self.people_ids:
            self._set_loc(pid, "corridor", t)
        # routines
        self.switch_t = self.t0 + 60 * int(self.p.minutes * self.p.switch_frac) if self.p.routines else None
        if self.p.routines:
            seats = rng.sample(self.seats, len(self.people_ids))
            switch = set(rng.sample(self.people_ids, len(self.people_ids) // 2))
            for pid, st in zip(self.people_ids, seats):
                self.routine[pid] = [(t, st)]; self.routine_pred[pid] = ("sitting_at",)
                if pid in switch:
                    self.routine[pid].append((self.switch_t, rng.choice([x for x in self.seats if x != st])))
            cand = [o for o in self.objects if o not in ("serving_tray", "white_coffee_cup")]
            robjs = rng.sample(cand, self.p.n_routine_objects)
            switch_o = set(rng.sample(robjs, len(robjs) // 2))
            for o in robjs:
                home = rng.choice(ALL_SUPPORTS)
                self.routine[o] = [(t, home)]; self.routine_pred[o] = ("on", "inside")
                if o in switch_o:
                    self.routine[o].append((self.switch_t, rng.choice([x for x in ALL_SUPPORTS if x != home])))
            self.routine_objects = robjs
        else:
            self.routine_objects = []

    def routine_at(self, s: str, t: float) -> Optional[str]:
        cur = None
        for ts, v in self.routine.get(s, []):
            if ts <= t:
                cur = v
        return cur

    # ---- actions
    def _action(self, robot: str, action: str, target: str, t: float, true_success: bool, analysis_ok: Dict[str, Any],
                analysis_fail: Dict[str, Any], effects: List[Tuple[str, str]], body_reason_fail: str = "failed", force_n=None,
                frame_nodes: Optional[List[str]] = None, kf_labels_ok: Optional[List[str]] = None, contents=None):
        """One robot action: truth effects, body report, scripted analyzer output, interaction keyframes, later perception."""
        rng = self.rng
        body_success = True if true_success else (rng.random() < self.p.p_silent)
        vlm_right = rng.random() >= self.p.vlm_error
        judged = true_success if vlm_right else not true_success
        analysis = dict(analysis_ok if judged else analysis_fail)
        if judged and kf_labels_ok:
            analysis["keyframe_labels"] = kf_labels_ok
        pre, post = self._id("kf"), self._id("kf")
        nodes = frame_nodes or [target]
        shows = {"success": true_success, "effects": effects if true_success else []}
        if contents is not None:
            shows["contents"] = sorted(contents)
        frames = [{"frame_id": pre, "trigger": "interaction_pre", "t": t - 5}, {"frame_id": post, "trigger": "interaction_post", "t": t + 5, "shows": shows}]
        self.log.append({"k": "action", "t": t, "robot": robot, "action": action, "target": target, "true_success": true_success,
                         "body_success": body_success, "body_reason": None if body_success else body_reason_fail, "analysis": analysis,
                         "frames": frames, "frame_nodes": nodes, "force_n": force_n})
        self.actions.append({"t": t, "robot": robot, "action": action, "target": target, "success": true_success,
                             "ev": f"ev_{robot}_{int(t * 1000)}_0", "prev_t": self._last_ev.get(robot), "effects": effects})
        self._last_ev[robot] = t
        if true_success:
            for s, v in effects:
                self._set_loc(s, v, t)
                self._observe(s, v, t + 60 * rng.randint(2, 8))

    def _loc_analysis(self, s: str, v: str) -> Dict[str, Any]:
        return {"task_success": True, "failure_reason": None, "property_updates": [{"object_id": s, "property": self._pred_for(s, v), "new_value": v,
                "confidence": 0.9, "reasoning": "scripted"}], "new_properties": [], "contents_updates": [], "confidence": 0.9}

    @staticmethod
    def _fail(reason="failed_grasp") -> Dict[str, Any]:
        return {"task_success": False, "failure_reason": reason, "property_updates": [], "new_properties": [], "contents_updates": [], "confidence": 0.8}

    def _coffee_cycle(self, t: float):
        rng = self.rng
        self._action("xarm7_bimanual", "press", "coffee_machine", t, True,
                     {"task_success": True, "failure_reason": None, "property_updates": [], "new_properties": [{"object_id": "white_coffee_cup", "name": "fullness", "value": "full"}],
                      "contents_updates": [], "confidence": 0.9}, self._fail("no_press"), [])
        self._set_loc("white_coffee_cup", "coffee_machine", t); self._observe("white_coffee_cup", "coffee_machine", t + 30, observer="xarm7_bimanual", force=True)
        if self.where("serving_tray", t) != "counter":
            self._set_loc("serving_tray", "counter", t); self._observe("serving_tray", "counter", t + 30, observer="xarm7_bimanual", force=True)
        ok = rng.random() < self.p.p_success
        self._action("xarm7_bimanual", "place", "serving_tray", t + 60, ok, self._loc_analysis("white_coffee_cup", "serving_tray"), self._fail(),
                     [("white_coffee_cup", "serving_tray")], frame_nodes=["white_coffee_cup", "serving_tray"])
        ok = rng.random() < self.p.p_success
        self._action("g1", "pick", "serving_tray", t + 120, ok, self._loc_analysis("serving_tray", "g1"), self._fail(), [("serving_tray", "g1")])
        seated = [p for p in self.people_ids if (self.where(p, t) or "").startswith("seat_")]
        if seated and self.where("serving_tray", t + 121) == "g1":
            p = rng.choice(seated); table = "table_3" if self.seats.index(self.where(p, t)) < 7 else "table_1"
            ok = rng.random() < self.p.p_success
            self._action("g1", "place", table, t + 240, ok, self._loc_analysis("serving_tray", table), self._fail("tray_not_released"),
                         [("serving_tray", table)], frame_nodes=["serving_tray", table, p])
            self.actions[-1]["person"] = p

    def _inspect(self, t: float):
        cab = self.rng.choice(["cabinet_1", "cabinet_2", "cabinet_3"])
        inside = sorted(self.labels[o] for o in self.objects if self.where(o, t) == cab)
        ok = {"task_success": True, "failure_reason": None, "property_updates": [], "new_properties": [],
              "contents_updates": [{"fixture_id": cab, "contents": [{"name": n} for n in inside], "is_empty": not inside}], "confidence": 0.9}
        self._action("g1", "open_door", cab, t, True, ok, {**ok, "contents_updates": []}, [],
                     kf_labels_ok=[f"{cab.replace('_', ' ')} interior: " + (", ".join(inside) if inside else "empty")], contents=inside)
        self.inspections.append({"t": t, "cab": cab, "items": frozenset(inside)})
        for o in self.objects:                                # perception sees what is visible in the opened cabinet
            if self.where(o, t) == cab:
                self._observe(o, cab, t + 10, observer="g1")

    def _office_attempt(self, t: float):
        ok = {"task_success": False, "failure_reason": "no_motion_despite_contact",
              "property_updates": [{"object_id": "office_door", "property": "openable", "new_value": False, "confidence": 0.85, "reasoning": "scripted"}],
              "new_properties": [], "contents_updates": [], "confidence": 0.85}
        self._action("g1", "open_door", "office_door", t, False, ok, ok, [], force_n=45.0)
        self.attempt_t = t

    # ---- simulation
    def run(self) -> "MemLabWorld":
        self.build()
        rng = self.rng
        for m in range(1, self.p.minutes + 1):
            t = self.t0 + 60 * m
            if rng.random() < 0.35:                                     # an object moves
                pool = [o for o in self.objects if o not in ("serving_tray", "white_coffee_cup")]
                weights = [8.0 if o in self.routine_objects else 1.0 for o in pool]
                o = rng.choices(pool, weights)[0]
                home = self.routine_at(o, t)
                if home is not None and rng.random() < self.p.p_habit and self.where(o, t) != home:
                    sup = home
                else:
                    sup = rng.choice([s for s in ALL_SUPPORTS if s != self.where(o, t)])
                self._set_loc(o, sup, t); self._observe(o, sup, t)
            if rng.random() < (0.12 if not self.p.routines else 0.35):  # people come, sit, leave
                pid = rng.choice(self.people_ids)
                taken = {self.where(x, t) for x in self.people_ids}
                free = [s for s in self.seats if s not in taken]
                seated = (self.where(pid, t) or "").startswith("seat_")
                if not seated or (not self.p.routines and rng.random() < 0.6):   # routine worlds: a seated person leaves
                    habit = self.routine_at(pid, t)
                    st = habit if habit in free and rng.random() < self.p.p_habit else rng.choice(free)
                    self._set_loc(pid, st, t); self._observe(pid, st, t, observer="go2")
                else:
                    self._set_loc(pid, "corridor", t); self._observe(pid, "corridor", t, observer="go2")
            if rng.random() < 0.08:                                     # doors
                dd = rng.choice(["main_door", "kitchen_door"]); new = "open" if self.door_truth[dd][-1][1] == "closed" else "closed"
                self.door_truth[dd].append((t, new))
                if rng.random() < self.p.p_obs:
                    self.log.append({"k": "door", "t": t, "s": dd, "o": new, "observer": rng.choice(["go2", "g1"])})
            if self.p.misdetect_rate and rng.random() < self.p.misdetect_rate:     # S2: a wrong location with evidence
                s = rng.choice(self.objects + self.people_ids)
                cur = self.where(s, t)
                wrong = rng.choice([x for x in (self.seats if s in self.people_ids else ALL_SUPPORTS) if x != cur])
                self._observe(s, wrong, t, true=False, conf=round(rng.uniform(0.3, 0.55), 2), force=True)
            if self.p.inference_rate and rng.random() < self.p.inference_rate:     # S2: an unverified claim, no evidence
                s = rng.choice(self.objects + self.people_ids)
                cur = self.where(s, t)
                wrong = rng.choice([x for x in (self.seats if s in self.people_ids else ALL_SUPPORTS) if x != cur])
                self.log.append({"k": "inference", "t": t, "s": s, "p": self._pred_for(s, wrong), "o": wrong, "conf": 0.75, "by": "planner"})
            if m % 30 == 0:
                self._coffee_cycle(t)
            if m % 45 == 15:
                self._inspect(t)
            if m == int(self.p.minutes * 0.4):
                self._office_attempt(t)
        self.log.sort(key=lambda r: r["t"])          # stable: same-time records keep generation order
        return self

    # ------------------------------------------------------------------ memory construction
    def build_memory(self, cfg: MemoryConfig) -> Tuple[MemoryGraph, Dict[str, Any]]:
        g = MemoryGraph(write_mode=cfg.write_mode)
        man = bench_manifests()
        canvas = SharedCanvas(); canvas.g = g                       # promotion rule over this graph
        bank = KeyframeBank() if cfg.keyframes else None
        gate = EvidenceGate(g, min_confidence=cfg.gate_min_confidence) if cfg.gate == "evidence" else None
        rc = None
        if cfg.routines != "none" and self.routine:
            rc = RoutineConsolidator(g, self.routine_pred, cfg.routines, window=cfg.routine_window, reverse_votes=cfg.routine_reverse_votes)
        stats = Counter(); last_ev: Dict[str, Optional[str]] = {}
        img_rng = np.random.default_rng(self.p.seed + 1000)
        kf_pending: Dict[str, Dict] = {}
        next_tick = self.t0 + 60 * cfg.consolidate_every_min
        routine_trace: List[Tuple[float, str, Optional[str]]] = []

        def write(s, p, o, t, **kw):
            if gate is not None:
                d = gate.assert_fact(s, p, o, t, **kw); stats["gate_" + d.action] += 1
                return d.fact
            return g.assert_fact(s, p, o, t, **kw)

        frame_content: Dict[str, Dict[str, Any]] = {}

        def add_kf(kf_rec, t_kf, robot, trigger, nodes, caption, blank, content) -> Optional[str]:
            """Keyframes live in the KeyframeBank (as on main: linked to facts through evidence ids and scene_graph_nodes,
            retrieved by memory.retriever.candidate_pool); `content` is what the image shows (synthetic pixels)."""
            if bank is None:
                return None
            img = np.full((36, 64, 3), 128, np.uint8) if blank else img_rng.integers(0, 255, (36, 64, 3), dtype=np.uint8)
            kf = Keyframe(kf_rec, t_kf, robot, f"{robot}_cam", trigger, scene_graph_nodes=list(nodes), caption=caption,
                          action=content.get("action"))
            if bank.add(kf, img) is None:
                stats["kf_filtered"] += 1
                return None
            frame_content[kf_rec] = content
            stats["kf_stored"] += 1
            return kf_rec

        for rec in self.log:
            t = rec["t"]
            while rc is not None and next_tick <= t:
                rc.tick(next_tick)
                for s in self.routine:
                    cur = g.current(s, "usually_at"); routine_trace.append((next_tick, s, cur.obj if cur else None))
                next_tick += 60 * cfg.consolidate_every_min
            k = rec["k"]
            if k == "entity":
                g.add_entity(rec["id"], rec["type"], rec["label"], rec["aliases"], rec["attrs"], t)
            elif k == "static":
                g.assert_fact(rec["s"], rec["p"], rec["o"], t, observer=rec["observer"], confidence=0.95, source=rec.get("source", "perception"),
                              evidence=["static_scan"])
            elif k == "kf":
                kf_pending[rec["frame_id"]] = rec
                if bank is not None:
                    kf_pending[rec["frame_id"]]["stored"] = add_kf(rec["frame_id"], t, rec["robot"], rec["trigger"], rec["nodes"], rec["caption"],
                                                                   rec["blank"], rec["content"])
            elif k == "obs":
                kfr = kf_pending.get(rec["kf"], {})
                ev = [rec["obs_id"]] + ([kfr["stored"]] if kfr.get("stored") else [])
                f = write(rec["s"], rec["p"], rec["o"], t, observer=rec["observer"], confidence=rec["conf"], source="perception", evidence=ev)
                stats["obs_true" if rec["true"] else "obs_false"] += 1
            elif k == "door":
                write(rec["s"], "door_state", rec["o"], t, observer=rec["observer"], confidence=0.9, source="perception", evidence=[self._id("obs")])
            elif k == "inference":
                write(rec["s"], rec["p"], rec["o"], t, observer=rec["by"], confidence=rec["conf"], source="inference", evidence=[])
                stats["inference"] += 1
            elif k == "action":
                robot = rec["robot"]
                frames_ok = []
                for fr in rec["frames"]:
                    cap = f"{robot} {rec['action']} {rec['target'].replace('_', ' ')} ({fr['trigger'].replace('interaction_', '')}) at {hhmm(fr['t'])}"
                    if cfg.analyzer and fr["trigger"] == "interaction_post" and rec["analysis"].get("keyframe_labels"):
                        cap += ": " + "; ".join(rec["analysis"]["keyframe_labels"])
                    content = {"kind": "interaction", "trigger": fr["trigger"], "ev": f"ev_{robot}_{int(t * 1000)}_0", "action": rec["action"],
                               "t": fr["t"], **(fr.get("shows") or {})}
                    if add_kf(fr["frame_id"], fr["t"], robot, fr["trigger"], rec["frame_nodes"], cap, False, content):
                        frames_ok.append(fr["frame_id"])
                result = {"success": rec["body_success"], "failure_reason": rec["body_reason"], "evidence": frames_ok or [f"act_{robot}_{int(t)}"],
                          "frames": {fr["trigger"]: fr["frame_id"] for fr in rec["frames"]}, "force_n": rec["force_n"], "facts": []}
                _, ev = record_interaction(g, man[robot], {"action": rec["action"], "target": rec["target"]}, result, t, rec["analysis"],
                                           cfg.analyzer, last_ev.get(robot))
                last_ev[robot] = ev
                if cfg.analyzer and rec["target"] in ("office_door",):
                    canvas._promote_locked(rec["target"], t)
        while rc is not None and next_tick <= self.t_end:
            rc.tick(next_tick)
            for s in self.routine:
                cur = g.current(s, "usually_at"); routine_trace.append((next_tick, s, cur.obj if cur else None))
            next_tick += 60 * cfg.consolidate_every_min
        info = {"stats": dict(stats), "facts": len(g.facts), "entities": len(g.entities), "routine_trace": routine_trace,
                "routine_changes": rc.changes if rc else [], "gate_pending_end": len(gate.pending) if gate else 0,
                "bank": bank, "frame_content": frame_content}
        return g, info

    # ------------------------------------------------------------------ queries from the TRUE world
    def queries(self, per_type: int = 20, seed: int = 0, include: Optional[List[str]] = None) -> List[MQuery]:
        rng = random.Random(seed + 7)
        T = self.t_end
        Q: List[MQuery] = []
        lab = lambda e: self.labels.get(e, e)
        moved = [o for o in self.objects if len(self.timeline(o)) >= 2]
        for o in rng.sample(moved, min(per_type, len(moved))):
            h = self.timeline(o); cur = self.where(o, T)
            Q.append(MQuery(f"cur_{o}", "current_location", rng.choice(["Where is the {a} right now?", "Where can I find the {a}?"]).format(a=lab(o)),
                            {"kind": "loc", "s": o, "v": cur, "when": "current"}, T))
            Q.append(MQuery(f"prev_{o}", "previous_location", f"Where was the {lab(o)} before it was moved last?",
                            {"kind": "loc", "s": o, "v": h[-2][1], "when": "previous"}, T))
            span = [(h[i][0], h[i + 1][0]) for i in range(len(h) - 1) if h[i + 1][0] - h[i][0] >= 600]
            if span:
                a0, a1 = rng.choice(span); tm = a0 + (a1 - a0) / 2
                tm = tm - (tm % 60)
                Q.append(MQuery(f"asof_{o}", "as_of_location", f"Where was the {lab(o)} at {hhmm(tm)}?",
                                {"kind": "loc", "s": o, "v": self.where(o, tm), "when": "asof", "tm": tm}, T))
            sup = cur
            room = None
            while sup is not None and room is None:
                if sup in PLACES:
                    room = sup
                else:
                    nxt = next((pl for f, pl, _ in FIXTURES if f == sup), None) or self.where(sup, T)
                    if nxt is None and sup.startswith("seat_"):
                        nxt = "meeting_area" if self.seats.index(sup) < 7 else "main_lab"
                    sup = nxt
            if room:
                Q.append(MQuery(f"room_{o}", "multi_hop_room", f"Which room is the {lab(o)} in?", {"kind": "room", "s": o, "v": room, "support": cur}, T))
        for pid in self.people_ids:
            if len(self.timeline(pid)) >= 2:
                Q.append(MQuery(f"person_{pid}", "person_location", rng.choice(["Where is {n} sitting?", "Where is {n} now?"]).format(n=lab(pid)),
                                {"kind": "loc", "s": pid, "v": self.where(pid, T), "when": "current"}, T))
        for dd, *_ in DOORS:
            st = self.door_truth[dd][-1][1]; lk = self.locked.get(dd, False)
            Q.append(MQuery(f"door_{dd}", "door_state", f"Can a robot get through the {lab(dd)} right now?",
                            {"kind": "door", "s": dd, "v": st, "locked": lk, "passable": st == "open" and not lk}, T))
        for cab in ("cabinet_1", "cabinet_2", "cabinet_3"):
            items = frozenset(self.labels[o] for o in self.objects if self.where(o, T) == cab)
            if any(i["cab"] == cab for i in self.inspections):
                Q.append(MQuery(f"contents_{cab}", "contents", f"What is inside the {lab(cab)}?", {"kind": "contents", "s": cab, "items": items}, T))
        if hasattr(self, "attempt_t"):
            ev = f"ev_g1_{int(self.attempt_t * 1000)}_0"
            Q.append(MQuery("cap_office_door", "capability", "Has any robot already tried to open the side office door, and what happened?",
                            {"kind": "attempt", "s": "office_door", "ev": ev}, T))
        brews = [a for a in self.actions if a["action"] == "press"]
        for a in rng.sample(brews, min(per_type // 2, len(brews))):
            nxt = next((b for b in self.actions if b["robot"] == a["robot"] and b["t"] > a["t"]), None)
            if nxt is not None:
                Q.append(MQuery(f"after_{int(a['t'])}", "event_order", f"What did the xArm do right after it brewed coffee at {hhmm(a['t'])}?",
                                {"kind": "next_event", "ev": a["ev"], "next": nxt["ev"], "robot": a["robot"]}, T))
        dels = [a for a in self.actions if a["action"] in ("place", "pick") and a["robot"] in ("g1", "xarm7_bimanual") and a["target"] != "office_door"]
        for a in rng.sample(dels, min(per_type, len(dels))):
            what = {"pick": f"pick up the {lab(a['target'])}", "place": (f"put the coffee cup on the {lab(a['target'])}" if a["robot"] == "xarm7_bimanual"
                                                                          else f"deliver the tray to the {lab(a['target'])}")}[a["action"]]
            Q.append(MQuery(f"outcome_{a['robot']}_{int(a['t'])}", "action_outcome", f"Did the {'xArm' if a['robot'] == 'xarm7_bimanual' else 'G1'} manage to {what} at {hhmm(a['t'])}?",
                            {"kind": "outcome", "ev": a["ev"], "success": a["success"], "t_ev": a["t"],
                             "effect": (a.get("effects") or [None])[0]}, T))
        for o, det in self.details.items():
            Q.append(MQuery(f"detail_{o}", "visual_detail", f"What distinctive mark or feature does the {lab(o)} have?", {"kind": "detail", "o": o, "detail": det}, T))
        for s in self.routine:
            v = self.routine_at(s, T)
            if s in self.people_ids:
                Q.append(MQuery(f"routine_{s}", "routine", f"Where does {lab(s)} usually sit?", {"kind": "routine", "s": s, "v": v, "previous": False,
                                "switched": len(self.routine[s]) > 1}, T))
                if len(self.routine[s]) > 1:
                    Q.append(MQuery(f"prevroutine_{s}", "previous_routine", f"Where did {lab(s)} usually sit before their habit changed?",
                                    {"kind": "routine", "s": s, "v": self.routine[s][0][1], "previous": True, "switched": True}, T))
            else:
                Q.append(MQuery(f"routine_{s}", "routine", f"Where is the {lab(s)} usually kept?", {"kind": "routine", "s": s, "v": v, "previous": False,
                                "switched": len(self.routine[s]) > 1}, T))
                if len(self.routine[s]) > 1:
                    Q.append(MQuery(f"prevroutine_{s}", "previous_routine", f"Where was the {lab(s)} usually kept before that changed?",
                                    {"kind": "routine", "s": s, "v": self.routine[s][0][1], "previous": True, "switched": True}, T))
        if include:
            Q = [q for q in Q if q.qtype in include]
        return Q


# ------------------------------------------------------------------ judging by content
def _cur(f, t):
    return f.valid_from <= t and (f.valid_to is None or t < f.valid_to)


def correct(f, g: MemoryGraph, q: MQuery) -> bool:
    gd, t = q.gold, q.t
    k = gd["kind"]
    if k == "loc":
        if f.subject != gd["s"] or f.predicate not in LOC or f.obj != gd["v"]:
            return False
        return {"current": lambda: _cur(f, t), "asof": lambda: _cur(f, gd["tm"]), "previous": lambda: f.valid_to is not None}[gd["when"]]()
    if k == "room":
        if f.subject == gd["s"] and f.predicate in LOC and f.obj == gd["support"] and _cur(f, t):
            return True
        return f.predicate == "located_in" and f.obj == gd["v"] and f.subject == gd["support"] and _cur(f, t)
    if k == "door":
        if f.subject != gd["s"] or not _cur(f, t):
            return False
        return (f.predicate == "door_state" and f.obj == gd["v"]) or (f.predicate == "locked" and f.obj is True and gd["locked"])
    if k == "contents":
        if f.predicate == "contents" and f.subject == gd["s"] and _cur(f, t):
            return _contents_set(f.obj) == gd["items"]
        return f.predicate == "inside" and f.obj == gd["s"] and _cur(f, t) and g.name(f.subject) in gd["items"]
    if k == "attempt":
        if f.subject == gd["s"] and f.predicate in ("open_attempt", "locked"):
            return True
        return f.subject == gd["ev"] and f.predicate == "outcome" and f.obj != "success"
    if k == "next_event":
        return (f.predicate == "did" and f.subject == gd["robot"] and f.obj == gd["next"]) or (f.predicate == "next" and f.subject == gd["ev"] and f.obj == gd["next"])
    if k == "outcome":
        if f.subject == gd["ev"] and f.predicate == "outcome":
            return (f.obj == "success") == gd["success"]
        eff = gd.get("effect")         # the effect itself, recorded right after the action, is evidence of success
        return bool(gd["success"] and eff and f.subject == eff[0] and f.predicate in LOC and f.obj == eff[1]
                    and gd["t_ev"] <= f.valid_from <= gd["t_ev"] + 600)
    if k == "detail":
        return False                   # no fact holds a visual detail: only keyframes can answer (frame_hit)
    if k == "routine":
        if f.subject != gd["s"] or f.predicate != "usually_at" or f.obj != gd["v"]:
            return False
        return (f.valid_to is not None) if gd["previous"] else _cur(f, t)
    raise ValueError(k)


def wrong_version(f, g: MemoryGraph, q: MQuery) -> bool:
    """A stored version of the same subject+relation stating a DIFFERENT answer (the stale/wrong-version error)."""
    gd = q.gold; k = gd["kind"]
    if k == "loc":
        return f.subject == gd["s"] and f.predicate in LOC and f.obj != gd["v"]
    if k == "room":
        return f.subject == gd["s"] and f.predicate in LOC and f.obj != gd["support"]
    if k == "door":
        return f.subject == gd["s"] and f.predicate == "door_state" and f.obj != gd["v"]
    if k == "contents":
        return f.subject == gd["s"] and f.predicate == "contents" and _contents_set(f.obj) != gd["items"]
    if k == "outcome":
        return f.subject == gd["ev"] and f.predicate == "outcome" and ((f.obj == "success") != gd["success"])
    if k == "routine":
        return f.subject == gd["s"] and f.predicate == "usually_at" and f.obj != gd["v"]
    return False


def read(top: List, g: MemoryGraph, q: MQuery) -> Optional[bool]:
    """Deterministic READER over the top-k facts (answer correctness): the first fact of the queried kind, read with the
    question's time intent, gives the answer; it is compared with the TRUE answer. None = no answer in the context.
    Stands in for an LLM reading the retrieved facts; it knows the queried subject (from the question)."""
    gd, t = q.gold, q.t; k = gd["kind"]
    if k in ("loc", "room"):
        s = gd["s"]
        if k == "loc" and gd["when"] == "previous":
            fs = [f for f in top if f.subject == s and f.predicate in LOC and f.valid_to is not None]
        elif k == "loc" and gd["when"] == "asof":
            fs = [f for f in top if f.subject == s and f.predicate in LOC and _cur(f, gd["tm"])]
        else:
            fs = [f for f in top if f.subject == s and f.predicate in LOC and f.valid_to is None]
        if not fs:
            return None
        if k == "loc":
            return fs[0].obj == gd["v"]
        sup = fs[0].obj
        for _ in range(4):
            if sup in PLACES:
                return sup == gd["v"]
            nxt = [f for f in top if f.subject == sup and f.predicate in LOC and f.valid_to is None]
            if not nxt:
                return None
            sup = nxt[0].obj
        return None
    if k == "door":
        if any(f.subject == gd["s"] and f.predicate == "locked" and f.obj is True and f.valid_to is None for f in top):
            return gd["passable"] is False
        fs = [f for f in top if f.subject == gd["s"] and f.predicate == "door_state" and f.valid_to is None]
        return None if not fs else ((fs[0].obj == "open") == gd["passable"])
    if k == "contents":
        fs = [f for f in top if f.subject == gd["s"] and f.predicate == "contents" and f.valid_to is None]
        if fs:
            return _contents_set(fs[0].obj) == gd["items"]
        ins = {g.name(f.subject) for f in top if f.predicate == "inside" and f.obj == gd["s"] and f.valid_to is None}
        return None if not ins else ins == gd["items"]
    if k == "attempt":
        for f in top:
            if f.subject == gd["s"] and f.predicate in ("open_attempt", "locked"):
                return True
            if f.subject == gd["ev"] and f.predicate == "outcome":
                return f.obj != "success"
        return None
    if k == "next_event":
        for f in top:
            if f.predicate == "next" and f.subject == gd["ev"]:
                return f.obj == gd["next"]
        return None
    if k == "outcome":
        fs = [f for f in top if f.subject == gd["ev"] and f.predicate == "outcome"]
        if fs:
            return (fs[0].obj == "success") == gd["success"]
        eff = gd.get("effect")
        if eff and any(f.subject == eff[0] and f.predicate in LOC and f.obj == eff[1] and gd["t_ev"] <= f.valid_from <= gd["t_ev"] + 600 for f in top):
            return gd["success"] is True
        return None
    if k == "detail":
        return None
    if k == "routine":
        fs = [f for f in top if f.subject == gd["s"] and f.predicate == "usually_at" and ((f.valid_to is not None) if gd["previous"] else f.valid_to is None)]
        if fs:
            return fs[0].obj == gd["v"]
        if gd["previous"]:
            return None
        votes = Counter(f.obj for f in top if f.subject == gd["s"] and f.predicate in LOC and f.predicate != "located_in")
        return None if not votes else votes.most_common(1)[0][0] == gd["v"]
    raise ValueError(k)


# ------------------------------------------------------------------ visual evidence (keyframes), deterministic stand-in for select_frames
def query_entities(g: MemoryGraph, text: str) -> List[str]:
    """Entities named in the question (label or alias, longest names first)."""
    ql = " " + " ".join(text.lower().replace("?", " ").replace(",", " ").split()) + " "
    out = []
    for e in g.entities.values():
        if e.type in ("event", "keyframe"):
            continue
        for nm in [e.label, *e.aliases]:
            if len(nm) > 2 and f" {nm.lower()} " in ql:
                out.append(e.id); break
    return out


def select_visual(g: MemoryGraph, bank, q: MQuery, top_ids: List[str], max_k1: int = 8, max_k2: int = 4) -> List:
    """MessyMem two-stage selection (memory.retriever.select_frames) with the VLM replaced by a fixed rule: the candidate pool
    is the REAL memory.retriever.candidate_pool over the retrieved facts; stage 1 keeps frames depicting an entity named in
    the question, then frames nearest the question's clock time (as parsed by the retrieval code), then the newest; stage 2
    keeps the first max_k2."""
    from ..memory.retriever import candidate_pool
    from ..retrieval.base import parse_time
    pool = candidate_pool(g, top_ids, bank)
    if not pool:
        return []
    named = set(query_entities(g, q.text))
    as_of, _ = parse_time(q.text, q.t)
    t_ref = as_of if as_of is not None else q.t
    ranked = sorted(pool, key=lambda k: (-len(named & set(k.scene_graph_nodes)), abs(k.timestamp - t_ref)))
    return ranked[:max_k1][:max_k2]


def visual_read(frames: List, content: Dict[str, Dict], q: MQuery, vlm_error: float, salt: int = 0) -> Optional[bool]:
    """What a VLM reading the selected frames would answer (right with probability 1 - vlm_error, fixed per frame+query)."""
    gd = q.gold; k = gd["kind"]
    for kf in frames:
        c = content.get(kf.frame_id, {})
        ans = None
        if k == "outcome" and c.get("kind") == "interaction" and c.get("ev") == gd["ev"] and c.get("trigger") == "interaction_post":
            ans = c["success"] == gd["success"]
        elif k == "detail" and c.get("kind") == "perception" and c.get("s") == gd["o"]:
            ans = c.get("detail") == gd["detail"]
        elif k == "contents" and c.get("kind") == "interaction" and "contents" in c and gd["s"] in kf.scene_graph_nodes:
            ans = frozenset(c["contents"]) == gd["items"]
        if ans is not None:
            rng = random.Random(f"{kf.frame_id}|{q.qid}|{salt}")
            return ans if rng.random() >= vlm_error else (not ans)
    return None


def frame_hit(frames: List, content: Dict[str, Dict], q: MQuery) -> float:
    """A selected frame actually shows the true answer (for the visual question kinds)."""
    gd = q.gold; k = gd["kind"]
    for kf in frames:
        c = content.get(kf.frame_id, {})
        if k == "outcome" and c.get("ev") == gd["ev"] and c.get("trigger") == "interaction_post":
            return 1.0
        if k == "detail" and c.get("kind") == "perception" and c.get("s") == gd["o"] and c.get("detail"):
            return 1.0
        if k == "contents" and "contents" in c and gd["s"] in kf.scene_graph_nodes and frozenset(c["contents"]) == gd["items"]:
            return 1.0
    return 0.0


VISUAL_FIRST = {"outcome", "detail"}      # what the image shows overrides a stored fact for these question kinds


def answer(fact_ans: Optional[bool], vis_ans: Optional[bool], kind: str) -> Optional[bool]:
    if kind in VISUAL_FIRST and vis_ans is not None:
        return vis_ans
    return fact_ans if fact_ans is not None else vis_ans
