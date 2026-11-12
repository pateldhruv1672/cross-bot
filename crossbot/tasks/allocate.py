"""Capability-based allocation of task steps to robots.

For each step: every deployed robot is checked against (1) the skill's hardware requirements in its resume, (2) a
policy bound for it in this environment's registry, (3) payload vs the object's mass, (4) kinematics in the current
world state (fixed-base reach, hand height range, sensor range, closed doors and whether anyone can open them), and
(5) holding chains (a step that needs held_by(object, self) can only go to the robot holding it; the robot that starts
a chain must be able to do every step of it). Feasible robots are ranked by estimated time: travel at the resume's
nav speed + door opening + the skill's nominal duration + a penalty for less-proven policies. Every refusal keeps its
reasons, so the plan explains why a robot was not chosen.
"""
from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple

from ..core.capability import skill_gaps
from .graph import unresolved

PREFER_BONUS_S = 60.0          # a pack's role hint outweighs policy-status differences, not infeasibility
STATUS_PENALTY_S = {"verified_hw": 0.0, "verified_sim": 2.0, "implemented": 5.0, "untrained": 20.0, "planned": 40.0}
SPATIAL = ("reach", "sees", "near")


class Allocator:
    def __init__(self, world, catalog, registry):
        self.w, self.cat, self.reg = world, catalog, registry

    # ---- static (resume + registry + payload) ----
    def static_gaps(self, rid: str, skill: str, params: Dict[str, Any]) -> List[str]:
        concrete = {k: v for k, v in params.items() if not unresolved(v)}
        return skill_gaps(self.w.resumes[rid], skill, self.cat, self.reg, concrete, self.w.attrs_of)

    def door_openers(self, door: str) -> List[str]:
        return [r for r in self.w.R if not self.static_gaps(r, "open_door", {"door": door})]

    # ---- dynamic (current world state) ----
    def spatial_target(self, spec, params) -> Optional[str]:
        for c in spec.pre:
            if c.pred in SPATIAL and c.a == "self" and c.b in params:
                return params[c.b]
        return None

    def plan_for(self, rid: str, skill: str, params: Dict[str, Any]) -> Tuple[bool, List[str], List[Dict[str, Any]], float]:
        """(feasible, reasons, prerequisite actions [{robot, action, target, args}], estimated seconds)."""
        w, spec = self.w, self.cat.get(skill)
        r, st = w.resumes[rid], w.R[rid]
        pre: List[Dict[str, Any]] = []
        t = spec.nominal_s
        key, impl, _ = self.reg.resolve(r, spec.name)
        t += STATUS_PENALTY_S.get(impl.status if impl else "planned", 40.0)
        for c in spec.pre:                                         # holding chains
            if c.pred == "held_by" and c.b == "self" and not c.negated:
                obj = params.get(c.a)
                holder = w.facts.obj(obj, "held_by")
                if holder is not None and holder != rid:
                    return False, [f"{obj} is held by {holder}; only the holder can continue the chain"], [], 0.0
                if holder is None:
                    return False, [f"{rid} does not hold {obj}"], [], 0.0
        dest = params.get("dest") or params.get("target") if spec.name in ("navigate_to", "carry") else None
        tgt = dest or self.spatial_target(spec, params)
        if spec.name == "survey":
            ts = params["targets"] if isinstance(params["targets"], list) else [params["targets"]]
            tgt = ts[0]
            pose = tuple(w.regions[tgt].waypoints[0]) + (0.0,) if tgt in w.regions else w.approach_pose(rid, tgt)
        elif tgt is not None and tgt in w.E:
            pose = w.approach_pose(rid, tgt)
        else:
            pose = None
        if not st["mobile"]:
            for c in spec.pre:
                if c.pred in SPATIAL:
                    ok, why = w.check(rid, c, params)
                    if not ok:
                        return False, [f"fixed base: {why}"], [], 0.0
            return True, [], pre, t
        # mobile: height range for reach targets, then doors, then approach
        need_move = False
        for c in spec.pre:
            if c.pred in SPATIAL and c.a == "self":
                ok, why = w.check(rid, c, params)
                if not ok:
                    if c.pred == "reach" and "height" in why:
                        return False, [why], [], 0.0
                    need_move = True
        if spec.name in ("navigate_to", "carry", "survey"):
            need_move = True
        if pose is not None and need_move:
            for d in w.blocked_doors(rid, pose):
                if d == "<unreachable>":
                    return False, [f"no path from {rid} to {tgt}"], [], 0.0
                openers = self.door_openers(d)
                if rid in openers:
                    pre += [{"robot": rid, "action": "navigate_to", "target": d, "args": {}},
                            {"robot": rid, "action": "open_door", "target": d, "args": {}}]
                    t += self.cat.get("open_door").nominal_s
                elif openers:
                    h = min(openers, key=lambda o: w.path(w.pos(o), w.pos(d))[1])
                    pre += [{"robot": h, "action": "navigate_to", "target": d, "args": {}},
                            {"robot": h, "action": "open_door", "target": d, "args": {}, "helper_for": rid}]
                    t += self.cat.get("open_door").nominal_s + 10.0
                else:
                    return False, [f"path to {tgt} crosses closed door {d} and no deployed robot can open it"], [], 0.0
            _, dist = w.path(w.pos(rid), pose)
            t += dist / r.locomotion.nav_speed_mps
            if spec.name not in ("navigate_to", "carry", "survey"):
                pre.append({"robot": rid, "action": "navigate_to", "target": tgt, "args": {}})
                t += self.cat.get("navigate_to").nominal_s * 0.2
        return True, [], pre, t

    def chain_ok(self, rid: str, chain_steps: List[Tuple[str, Dict[str, Any]]]) -> List[str]:
        why = []
        for sk, ps in chain_steps:
            g = self.static_gaps(rid, sk, ps)
            if g:
                why.append(f"cannot continue the holding chain with {sk}: " + "; ".join(g))
        return why

    def allocate(self, skill: str, params: Dict[str, Any], chain_tail: Optional[List[Tuple[str, Dict[str, Any]]]] = None,
                 exclude: Optional[Dict[str, str]] = None, prefer: Optional[List[str]] = None) -> Dict[str, Any]:
        cands, refused = [], {}
        for rid in self.w.R:
            if rid in (exclude or {}):
                refused[rid] = [f"failed when tried: {exclude[rid]}"]; continue
            g = self.static_gaps(rid, skill, params)
            if not g and chain_tail:
                g = self.chain_ok(rid, chain_tail)
            if g:
                refused[rid] = g; continue
            ok, why, pre, t = self.plan_for(rid, skill, params)
            if not ok:
                refused[rid] = why; continue
            hint = bool(prefer) and (rid in prefer or self.w.resumes[rid].embodiment_class in prefer)
            cands.append({"robot": rid, "est_s": round(t, 1), "rank_s": round(t - (PREFER_BONUS_S if hint else 0.0), 1), "preferred": hint, "prerequisites": pre,
                          "policy": dict(zip(("key", "impl", "source"), self.reg.resolve(self.w.resumes[rid], self.cat.canonical(skill)))) })
        cands.sort(key=lambda c: c["rank_s"])
        for c in cands:
            k, impl, src = c["policy"]["key"], c["policy"]["impl"], c["policy"]["source"]
            c["policy"] = {"key": k, "backend": impl.backend, "kind": impl.kind, "status": impl.status, "source": src}
        return {"chosen": cands[0] if cands else None, "candidates": cands, "refused": refused}

    def capability_table(self, steps) -> Dict[str, Dict[str, Any]]:
        """Static (pre-execution) feasibility of every step for every deployed robot, with reasons."""
        out = {}
        for s in steps:
            out[s.id] = {rid: (self.static_gaps(rid, s.skill, s.params) or "ok") for rid in self.w.R}
        return out
