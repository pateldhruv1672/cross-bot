"""Station model for the xArm team: per-arm geometry from the robot resume + env-pack priors, object locations from
shared memory (never simulator truth), and world-rule reasoning from the pack rules. Used by the planner prompt,
the safety agent and the memory audit."""
from __future__ import annotations
import math
from typing import Any, Dict, List, Optional, Set, Tuple

from ....core.world import parse_atom
from .station import Arm

LOCATION = ("held_by", "on", "inside")


def current_facts(g) -> Set[Tuple[str, str, Any]]:
    out = set()
    for f in getattr(g, "facts", {}).values():
        if getattr(f, "valid_to", None) is None:
            o = f.obj if not isinstance(f.obj, list) else tuple(f.obj)
            out.add((f.subject, f.predicate, o))
    return out


class StationModel:
    def __init__(self, ctx):
        self.ctx = ctx
        pri = ctx.pack.load_priors()
        self.pri = {e.id: e for e in pri.entities}
        dep = ctx.pack.deployment.get(ctx.robot)
        self.mount = getattr(dep, "mount", None) if dep is not None and not isinstance(dep, dict) else (dep or {}).get("mount")
        m = self.pri[self.mount]
        yaw = math.radians(float(m.yaw_deg or 0.0))
        top = float((m.attrs or {}).get("top_height", m.pos[2]))
        self.arms: Dict[str, Arm] = {}
        for a in ctx.resume.manipulation.arms:
            x, y, z = a.mount_xyz
            o = (m.pos[0] + x * math.cos(yaw) - y * math.sin(yaw), m.pos[1] + x * math.sin(yaw) + y * math.cos(yaw), top + z)
            self.arms[a.id] = Arm(tuple(float(v) for v in o), float(a.reach_m), float(a.payload_kg))
        self.rules = [(r.name, [parse_atom(c) for c in r.if_], [parse_atom(c) for c in r.then]) for r in ctx.pack.rules]

    # ---------- positions ----------
    def prior_point(self, eid, depth=0) -> Optional[Tuple[float, float, float]]:
        e = self.pri.get(eid)
        if e is None or depth > 6:
            return None
        if e.parent:
            p = self.prior_point(e.parent, depth + 1)
            if p is None:
                return None
            off = e.offset or (0.0, 0.0, 0.0)
            return tuple(float(a) + float(b) for a, b in zip(p, off))
        return tuple(float(v) for v in e.pos)

    def reach_point(self, eid, facts, holding, depth=0):
        """Where an arm must go for entity eid, from memory: held -> that arm; resting on a movable or parented support ->
        follows it; resting on a fixture with a place point -> that point; else its own map prior."""
        if depth > 6:
            return None
        for arm, obj in holding.items():
            if obj == eid:
                return self.arms[arm].origin
        e = self.pri.get(eid)
        if e is not None and e.place_point and not e.parent:
            return tuple(float(v) for v in e.place_point)
        sup = next((o for s, p, o in facts if s == eid and p in ("on", "inside") and isinstance(o, str)), None)
        if sup is not None and sup in self.pri:
            se = self.pri[sup]
            if se.type in ("object", "robot") or se.parent or se.place_point:
                return self.reach_point(sup, facts, holding, depth + 1)
        return self.prior_point(eid)

    def points(self, facts, holding, ids) -> Dict[str, Tuple[float, float, float]]:
        out = {}
        for e in ids:
            p = self.reach_point(e, facts, holding)
            if p is not None:
                out[e] = p
        return out

    def station_ids(self, ids) -> List[str]:
        """Entities near this station (within 3 m of the mount): what the arms could ever touch."""
        mp = self.prior_point(self.mount)
        out = []
        for e in ids:
            p = self.prior_point(e)
            if p is not None and e not in (self.mount, self.ctx.robot) and math.dist(p[:2], mp[:2]) <= 3.0:
                out.append(e)
        return sorted(out)

    def attrs(self, ids) -> Dict[str, Dict[str, Any]]:
        out = {}
        ents = getattr(self.ctx.canvas.g, "entities", {}) or {}
        for e in ids:
            a = dict((self.pri[e].attrs or {}) if e in self.pri else {})
            ce = ents.get(e)
            if ce is not None and getattr(ce, "attrs", None):
                a.update(ce.attrs)
            a["_type"] = self.pri[e].type if e in self.pri else getattr(ce, "type", None)
            out[e] = a
        return out

    # ---------- world rules ----------
    def _match(self, conds, facts, env=None, i=0):
        env = env or {}
        if i == len(conds):
            yield dict(env); return
        neg, p, a, b = conds[i]
        val = lambda x: env.get(x, x) if isinstance(x, str) and x.startswith("?") else x
        A, B = val(a), (val(b) if b is not None else "*")
        if neg:
            if not any(fp == p and (A.startswith("?") or s == A) and (B == "*" or str(B).startswith("?") or o == B) for s, fp, o in facts):
                yield from self._match(conds, facts, env, i + 1)
            return
        for s, fp, o in facts:
            if fp != p or (not A.startswith("?") and s != A) or (B != "*" and not str(B).startswith("?") and o != B):
                continue
            e2 = dict(env)
            if A.startswith("?"):
                e2[A] = s
            if isinstance(B, str) and B.startswith("?"):
                e2[B] = o
            yield from self._match(conds, facts, e2, i + 1)

    def activation(self, device, facts):
        """Rules conditioned on state(device, activated): (unmet rule names with their unmet conditions, effects the
        press would cause NOW). A press is only useful (and safe for a dispenser) when the rule's other conditions hold
        at the moment of the press."""
        trig = (False, "state", device, "activated")
        unmet, effects = [], set()
        for name, ifs, thens in self.rules:
            if trig not in ifs:
                continue
            rest = [c for c in ifs if c != trig]
            envs = list(self._match(rest, facts))
            if not envs:
                txt = " and ".join(("not " if n else "") + f"{p}({a}, {b})" for n, p, a, b in rest)
                unmet.append(f"rule '{name}' needs {txt} at the moment of the press")
            for env in envs:
                for neg, p, a, b in thens:
                    A, B = env.get(a, a), env.get(b, b) if b is not None else "true"
                    if not neg and not str(A).startswith("?") and not str(B).startswith("?"):
                        effects.add((A, p, B))
        return unmet, effects
