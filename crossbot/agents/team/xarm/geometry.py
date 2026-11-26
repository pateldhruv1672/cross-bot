"""Station model for the xArm team: per-arm geometry and object positions for the safety agent, the planner prompt and
the memory audit; world-rule reasoning from the pack rules.

Two sources, never mixed silently:
  * symbolic (privileged history only): arm bases from the robot resume mounted on the pack's station prior, object points
    from memory relations + pack map priors.
  * live (Isaac): arm bases/reach from the executor's DECLARED station calibration (an interface fact, read from a skill
    result's `measured`), object positions only from perceived/measured facts (`position` on skill-result facts). Pack
    priors are NOT used for positions in live runs (the scene may not be the café layout). Unknown -> the safety agent vetoes."""
from __future__ import annotations
import json, math
from typing import Any, Dict, List, Optional, Set, Tuple

from ....core.world import parse_atom
from .station import Arm


def hashable(o):
    """Fact objects can be measured records (dict) or lists; facts are compared as tuples, so make them hashable."""
    if isinstance(o, list):
        return tuple(hashable(x) for x in o)
    if isinstance(o, dict):
        return json.dumps(o, sort_keys=True, default=str)
    try:
        hash(o)
        return o
    except TypeError:
        return str(o)


def current_facts(g) -> Set[Tuple[str, str, Any]]:
    out = set()
    for f in getattr(g, "facts", {}).values():
        if getattr(f, "valid_to", None) is None:
            o = hashable(f.obj)
            out.add((f.subject, f.predicate, o))
    return out


class StationModel:
    def __init__(self, ctx, live: bool = False):
        self.ctx, self.live = ctx, live
        pri = ctx.pack.load_priors()
        self.pri = {e.id: e for e in pri.entities}
        dep = ctx.pack.deployment.get(ctx.robot)
        self.mount = getattr(dep, "mount", None) if dep is not None and not isinstance(dep, dict) else (dep or {}).get("mount")
        self.resume_arms = {a.id: a for a in ctx.resume.manipulation.arms}
        self.prior_arms: Dict[str, Arm] = {}
        m = self.pri.get(self.mount)
        if m is not None:
            yaw = math.radians(float(m.yaw_deg or 0.0))
            top = float((m.attrs or {}).get("top_height", m.pos[2]))
            for a in ctx.resume.manipulation.arms:
                x, y, z = a.mount_xyz
                o = (m.pos[0] + x * math.cos(yaw) - y * math.sin(yaw), m.pos[1] + x * math.sin(yaw) + y * math.cos(yaw), top + z)
                self.prior_arms[a.id] = Arm(tuple(float(v) for v in o), float(a.reach_m), float(a.payload_kg))
        self.rules = [(r.name, [parse_atom(c) for c in r.if_], [parse_atom(c) for c in r.then]) for r in ctx.pack.rules]

    # ---------- arms ----------
    def arms(self, calibration: Optional[Dict[str, Any]] = None) -> Dict[str, Arm]:
        """Live: only arms the executor declared (arm_bases {arm: [x, y, z]}, optional reach_m {arm: r} | r). Symbolic: resume on prior."""
        if not self.live:
            return dict(self.prior_arms)
        cal = calibration or {}
        bases = cal.get("arm_bases") or {}
        reach = cal.get("reach_m")
        out = {}
        for aid, b in bases.items():
            ra = self.resume_arms.get(aid)
            if ra is None or not isinstance(b, (list, tuple)) or len(b) != 3:
                continue
            r = reach.get(aid) if isinstance(reach, dict) else reach
            out[aid] = Arm(tuple(float(v) for v in b), float(r if r is not None else ra.reach_m), float(ra.payload_kg))
        return out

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

    def reach_point(self, eid, facts, holding, arms, poses=None, depth=0):
        if depth > 6:
            return None
        for arm, obj in holding.items():
            if obj == eid and arm in arms:
                return arms[arm].origin
        if poses and eid in poses:
            return tuple(float(v) for v in poses[eid]["position"])
        if self.live:
            sup = next((o for s, p, o in facts if s == eid and p in ("on", "inside") and isinstance(o, str)), None)
            return self.reach_point(sup, facts, holding, arms, poses, depth + 1) if sup and poses and sup in poses else None
        e = self.pri.get(eid)
        if e is not None and e.place_point and not e.parent:
            return tuple(float(v) for v in e.place_point)
        sup = next((o for s, p, o in facts if s == eid and p in ("on", "inside") and isinstance(o, str)), None)
        if sup is not None and sup in self.pri:
            se = self.pri[sup]
            if se.type in ("object", "robot") or se.parent or se.place_point:
                return self.reach_point(sup, facts, holding, arms, poses, depth + 1)
        return self.prior_point(eid)

    def points(self, facts, holding, ids, arms, poses=None) -> Dict[str, Tuple[float, float, float]]:
        out = {}
        for e in ids:
            p = self.reach_point(e, facts, holding, arms, poses)
            if p is not None:
                out[e] = p
        return out

    def station_ids(self, ids, poses=None) -> List[str]:
        """Entities this station could touch: live -> everything with a perceived position; symbolic -> priors within 3 m."""
        if self.live:
            return sorted(e for e in ids if poses and e in poses and e not in (self.ctx.robot,))
        mp = self.prior_point(self.mount)
        out = []
        for e in ids:
            p = self.prior_point(e)
            if p is not None and mp is not None and e not in (self.mount, self.ctx.robot) and math.dist(p[:2], mp[:2]) <= 3.0:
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
            a["_type"] = getattr(ce, "type", None) or (self.pri[e].type if e in self.pri else None)
            if "support" not in a:      # derived from the pack's declared vocabulary, never from a pose
                pe = self.pri.get(e)
                if a["_type"] in ("surface", "workstation"):
                    a["support"], a["_support_from"] = True, "type " + a["_type"]
                elif pe is not None and getattr(pe, "place_point", None) is not None:
                    a["support"], a["_support_from"] = True, "declared place point (receptacle slot)"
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
        """Rules conditioned on state(device, activated): (unmet conditions, effects the press would cause NOW)."""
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
