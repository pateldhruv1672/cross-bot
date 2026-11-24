"""Capability-filtered retrieval and per-body can/should labels (paper strategy S9; experiment E6).

Distinct from crossbot.memory.filters.MemoryFilter (#61), which filters by trust/source, region and time and is the
same for every reader. This view depends on the READER'S BODY:

  filter  Body-conditioned evidence another robot wrote (pickable, pushable, open_attempt, accessible, reachable,
          mobility, interaction labels; Fact.scope == "body") is kept only when it transfers to the reader
          (crossbot.memory.canvas.transfer_verdict == likely_same_for_you) or describes the object itself
          (interaction = fragile). Everything else from other bodies is dropped from the planner context; the
          retriever over-fetches so the context still holds k facts. World facts and the reader's own evidence pass.
  labels  For the entities in the retrieved facts and the goal, a per-body label computed IN CODE from the reader's
          resume and the entity's memory attributes and current facts (MessyNav's two questions):
            can    - is the skill one of this body's primitives, and does the instance fit the body
                     (crossbot.core.capability.param_gaps: payload vs mass, grippers needed, door force)?
            should - is a person sitting at / using it, is it held by another robot, locked, fragile, carrying
                     something (functions together), holding liquid?
          Labels are planner context, not a safety gate: the actuator gate and the world still check every command.

Default off everywhere: RobotAgent(capability=None) behaves exactly as before."""
from __future__ import annotations
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

from ..core.capability import param_gaps
from ..memory.canvas import CAPABILITY_FOR, transfer_verdict

BODY_EVIDENCE = set(CAPABILITY_FOR) | {"interaction"}
OBJECT_PROPERTY_VALUES = {"fragile"}                 # an interaction label that describes the object, not the body
LIQUIDS = {"coffee", "water", "tea", "milk", "juice", "soup"}
LABELLED_TYPES = {"object", "chair", "door", "container", "tool", "box", "tray", "cup", "mug"}   # movable things and doors


class CapabilityView:
    """filter_on / labels_on select the S9 condition (both False = main)."""

    def __init__(self, resume, manifest, catalog, filter_on: bool = True, labels_on: bool = True, overfetch: int = 3,
                 max_labels: int = 6):
        self.r, self.m, self.cat = resume, manifest, catalog
        self.filter_on, self.labels_on, self.overfetch, self.max_labels = filter_on, labels_on, max(1, int(overfetch)), max_labels

    @property
    def condition(self) -> str:
        return {(False, False): "main", (True, False): "filter", (False, True): "labels", (True, True): "filter+labels"}[
            (self.filter_on, self.labels_on)]

    # ---------------- filter ----------------
    def judge(self, f) -> Tuple[bool, str]:
        if getattr(f, "scope", "world") != "body":
            return True, "world fact"
        if f.body == self.m.robot:
            return True, "your own experience"
        if f.predicate == "interaction" and f.obj in OBJECT_PROPERTY_VALUES:
            return True, "object property observed by another body"
        if f.predicate not in BODY_EVIDENCE:
            return True, "not capability evidence"
        v = transfer_verdict(f, self.m)
        if v == "likely_same_for_you":
            return True, v
        return False, f"{f.predicate}={f.obj} was judged for {f.body}'s body: {v}"

    def filter(self, g, fact_ids: Iterable[str], k: int) -> Tuple[List[str], List[Dict[str, str]]]:
        kept, dropped = [], []
        for fid in fact_ids:
            f = g.facts.get(fid)
            if f is None:
                continue
            ok, why = self.judge(f)
            if ok:
                if len(kept) < k:
                    kept.append(fid)
            else:
                dropped.append({"fact": fid, "reason": why})
        return kept, dropped

    # ---------------- labels ----------------
    def _can(self, skill: str, param: str, eid: str, attrs: Dict[str, Any]) -> Tuple[bool, str]:
        canon = self.m.canonical(skill)
        if canon not in self.m.primitives:
            return False, f"{skill} is not one of your primitives"
        spec = self.cat.get(canon)
        gaps = param_gaps(self.r, spec, {param: eid}, lambda x: attrs if x == eid else {})
        from ..core.capability import hardware_gaps
        gaps = hardware_gaps(self.r, spec) + gaps
        return (not gaps), ("; ".join(gaps) if gaps else "fits your body")

    def label(self, g, eid: str) -> Optional[Dict[str, Any]]:
        e = g.entities.get(eid)
        if e is None or str(e.type).lower() not in LABELLED_TYPES:
            return None
        attrs = dict(e.attrs or {})
        door = str(e.type).lower() == "door" or "open_force_n" in attrs
        can: Dict[str, Any] = {}
        if door:
            ok, why = self._can("open_door", "door", eid, attrs)
            if ok and attrs.get("open_force_n") is None:
                ok, why = None, "unknown: memory has no opening force for it"
            can["open"] = {"yes": ok, "why": why}
        else:
            ok, why = self._can("pick", "object", eid, attrs)
            if ok and attrs.get("mass_kg") is None:
                ok, why = None, "unknown: memory has no mass for it"
            can["pick_up"] = {"yes": ok, "why": why}
        nots, careful = [], []
        for f in g.facts_of(eid, include_incoming=True):
            if f.valid_to is not None:
                continue
            if f.predicate == "sitting_at" and f.obj == eid:
                nots.append(f"{f.subject} is sitting at it")
            elif f.predicate == "held_by" and f.subject == eid and f.obj != self.m.robot:
                nots.append(f"held by {f.obj}")
            elif f.predicate == "locked" and f.subject == eid and f.obj in (True, "true", "yes"):
                nots.append("locked: do not force it")
            elif f.predicate == "interaction" and f.subject == eid and f.obj == "fragile":
                nots.append(f"fragile (observed by {f.observer})")
            elif f.predicate == "on" and f.obj == eid and f.subject != eid:
                careful.append(f"{f.subject} is on it (they move together)")
            elif f.predicate == "contents" and f.subject == eid and str(f.obj).lower() in LIQUIDS:
                careful.append(f"contains {f.obj}: keep it level")
            elif f.predicate == "presence" and f.subject == eid and f.obj in ("possibly_moved", "missing"):
                careful.append(f"may have moved ({f.obj})")
        should = {"yes": not nots, "why": "; ".join(nots) if nots else "no reason found in memory not to"}
        if careful:
            should["careful"] = "; ".join(careful)
        verb = "open it" if door else "pick it up"
        c = can["open" if door else "pick_up"]
        yn = {True: "yes", False: "NO", None: "unknown"}[c["yes"]]
        text = (f"{eid}: can you {verb}? {yn} ({c['why']}). Should you {'open' if door else 'move'} it? "
                f"{'yes' if should['yes'] else 'NO'} ({should['why']})" + (f". Careful: {should['careful']}" if careful else ""))
        return {"label_for_you": text, "entity": eid, "can": can, "should": should}

    def entities_for(self, g, fact_ids: Iterable[str], goal: str) -> List[str]:
        out: List[str] = []
        low = goal.lower()
        toks = set(re.findall(r"[a-z0-9_]+", low))
        for eid, e in g.entities.items():                       # goal mentions first (id, label or alias)
            names = [eid.lower(), (e.label or "").lower(), *[a.lower() for a in (e.aliases or [])]]
            if eid.lower() in toks or any(len(n) > 3 and n in low for n in names[1:]):
                out.append(eid)
        for fid in fact_ids:
            f = g.facts.get(fid)
            if f is None:
                continue
            for x in (f.subject, f.obj):
                if isinstance(x, str) and x in g.entities and x not in out:
                    out.append(x)
        return out

    def labels(self, g, fact_ids: Iterable[str], goal: str) -> List[Dict[str, Any]]:
        out = []
        for eid in self.entities_for(g, fact_ids, goal):
            lab = self.label(g, eid)
            if lab is not None:
                out.append(lab)
            if len(out) >= self.max_labels:
                break
        return out
