"""Capability matching: can THIS body do THIS skill (on THESE objects)? Pure functions of resume + catalog + attrs.

hardware_gaps(resume, skill)                  -> reasons the body can never do the skill (resume validation, allocation)
param_gaps(resume, skill, params, attrs)      -> reasons it cannot do this instance (payload vs object mass, door force)
skill_gaps(resume, skill, registry, ...)      -> all of the above + "no policy bound in this environment's registry"
An empty list means feasible at the capability level; kinematic feasibility (reach, height, doors on the path) is
checked by the world at execution time (crossbot.core.world).
"""
from __future__ import annotations
from typing import Any, Dict, List, Optional


def hardware_gaps(r, spec) -> List[str]:
    q, gaps = spec.requires, []
    if q.mobile and not r.mobile:
        gaps.append("needs a mobile base (resume base.type is fixed)")
    if q.min_arms and len(r.arms) < q.min_arms:
        gaps.append(f"needs >= {q.min_arms} arm(s), resume has {len(r.arms)}")
    if q.end_effector_any and not any(a.end_effector.type in q.end_effector_any for a in r.arms):
        have = sorted({a.end_effector.type for a in r.arms}) or ["no arms"]
        gaps.append(f"needs an end-effector of type {q.end_effector_any}, resume has {have}")
    if q.sensor_any and not set(q.sensor_any) & set(r.sensor_kinds()):
        gaps.append(f"needs a sensor of kind {q.sensor_any}, resume has {r.sensor_kinds()}")
    if q.fine_manipulation and not (r.manipulation and r.manipulation.fine_manipulation):
        gaps.append("needs fine manipulation (resume manipulation.fine_manipulation is false)")
    if q.door_force_of and not (r.manipulation and r.manipulation.door_force_n):
        gaps.append("needs door forces (resume manipulation.door_force_n is empty)")
    return gaps


def param_gaps(r, spec, params: Dict[str, Any], attrs_of) -> List[str]:
    """attrs_of(entity_id) -> dict of entity attributes (mass_kg, min_grippers, open_force_n, ...) or {} if unknown."""
    q, gaps = spec.requires, []
    if q.payload_of and params.get(q.payload_of):
        a = attrs_of(params[q.payload_of]) or {}
        mass, grippers = a.get("mass_kg"), int(a.get("min_grippers", 1))
        if grippers > len(r.hands()):
            gaps.append(f"{params[q.payload_of]} needs {grippers} grippers/hands, body has {len(r.hands())}")
        elif mass is not None:
            cap = r.payload(grippers)
            if mass > cap:
                gaps.append(f"{params[q.payload_of]} weighs {mass:g} kg > payload {cap:g} kg ({'two hands' if grippers >= 2 else 'one hand'})")
    if q.door_force_of and params.get(q.door_force_of) and r.manipulation:
        a = attrs_of(params[q.door_force_of]) or {}
        need, mode = a.get("open_force_n"), a.get("open_mode", "push")
        have = (r.manipulation.door_force_n or {}).get(mode)
        if need is not None and (have is None or have < need):
            gaps.append(f"{params[q.door_force_of]} needs {need:g} N to {mode}, body has {have if have is not None else 0:g} N")
    return gaps


def skill_gaps(r, skill: str, catalog, registry=None, params: Optional[Dict[str, Any]] = None, attrs_of=None,
               allowed_status: Optional[List[str]] = None) -> List[str]:
    canon = catalog.canonical(skill)
    if canon is None:
        return [f"unknown skill {skill!r}"]
    spec = catalog.skills[canon]
    gaps = hardware_gaps(r, spec)
    if registry is not None:
        key, impl, why = registry.resolve(r, canon)
        if impl is None:
            gaps.append(why)
        elif allowed_status and impl.status not in allowed_status:
            gaps.append(f"policy {key} status {impl.status} not in {allowed_status}")
    elif r.skill(canon) is None:
        gaps.append(f"{r.id} does not offer {canon}")
    if params is not None and attrs_of is not None:
        gaps += param_gaps(r, spec, params, attrs_of)
    return gaps
