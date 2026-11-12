"""Capability manifests, GENERATED from robot resumes (configs/robots/resumes/*.yaml, crossbot.core.resume).

The planner prompts (MessyNav/MessyMem style: robot limits as plain text) and the shared canvas transfer verdicts
consume Manifest; its API is unchanged from the hand-written version. Do not edit numbers here: edit the resume.
manifest_for(resume, registry) adds the skills an environment's policy registry binds to the robot (e.g. a datacenter
registry binding remove_module to the xArm station), so the agent's primitive list follows the environment.
Numbers are datasheet values or estimates (see each resume's status fields): VERIFY on the real hardware.
"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Dict, Iterable, List, Optional

from ..core.resume import RobotResume, load_resumes
from ..skills.catalog import load_catalog

_EE_PHRASE = {"parallel_gripper": "parallel grippers", "dexterous_hand": "dexterous hands", "suction": "suction cups"}


@dataclass
class Manifest:
    robot: str
    description: str
    mobile: bool
    arms: int
    end_effector: str
    payload_kg: float                 # per arm / gripper (0 = cannot carry in a hand)
    gripper_max_open_m: float
    reach_m: float
    footprint_m: Optional[List[float]]
    can_open_doors: Dict[str, bool]   # {"push": bool, "pull": bool}
    max_push_force_n: float
    max_pull_force_n: float
    primitives: Dict[str, str]        # name -> description (written into planner prompts)
    sensors: List[str]
    notes: str = ""
    verified: bool = False
    aliases: Dict[str, str] = field(default_factory=dict)   # alias -> canonical skill (planner compatibility)

    def limits_text(self) -> str:
        """Robot limits as plain text, the way MessyNav puts them in its prompts (App. B.2/B.3)."""
        lines = [f"- The robot is {self.description}."]
        if self.arms == 0 or self.payload_kg <= 0:
            lines += [("- It has NO arm or gripper" if self.arms == 0 else f"- It has {self.arms} arm(s) but NO hand or gripper")
                      + ": it cannot pick up, swipe, push open or carry objects in a hand.",
                      "- It can only move its body, observe, and ask another robot for help."]
        else:
            lines += [f"- It has {self.arms} arm(s) with {self.end_effector}.",
                      f"- It can only carry about {self.payload_kg:g} kg per {('hand' if 'hand' in self.end_effector else 'gripper')} at a time.",
                      f"- The gripper/hand can open up to {self.gripper_max_open_m * 100:.1f} cm wide.",
                      f"- Arm reach is about {self.reach_m:.2f} m from the base."]
        lines.append("- It is mobile." if self.mobile else "- Its base is FIXED: it cannot move to objects; objects must be within reach.")
        if self.footprint_m:
            lines.append(f"- The footprint is about {self.footprint_m[0]:.2f} m x {self.footprint_m[1]:.2f} m.")
        return "\n".join(lines)

    def canonical(self, action: Optional[str]) -> Optional[str]:
        return self.aliases.get(action, action)

    def to_dict(self):
        return asdict(self)


def manifest_from_resume(r: RobotResume, extra_skills: Iterable[str] = (), catalog=None, only: Optional[Iterable[str]] = None) -> Manifest:
    cat = catalog or load_catalog()
    names = [s.name for s in r.skills] + [s for s in extra_skills if s not in {x.name for x in r.skills}]
    if only is not None:
        keep = set(only); names = [n for n in names if n in keep]
    prims, aliases = {}, {}
    for n in names:
        spec = cat.get(n)
        prims[spec.name] = spec.description + ("" if not spec.params else f" [params: {', '.join(spec.params)}]")
        for a in spec.aliases:
            prims[a] = f"same as {spec.name}"
            aliases[a] = spec.name
    hands = r.hands()
    ee = sorted({a.end_effector.type for a in hands})
    ee_text = " and ".join(f"{_EE_PHRASE.get(t, t)} ({', '.join(sorted({a.end_effector.model for a in hands if a.end_effector.type == t}))})" for t in ee) or "none"
    forces = (r.manipulation.door_force_n if r.manipulation else {}) or {}
    door = "open_door" in prims
    return Manifest(
        robot=r.id, description=r.identity.description, mobile=r.mobile, arms=len(r.arms), end_effector=ee_text,
        payload_kg=r.payload(1), gripper_max_open_m=max([a.end_effector.max_open_m for a in hands] or [0.0]),
        reach_m=max([a.reach_m for a in hands] or [0.0]), footprint_m=list(r.base.footprint_m) if (r.mobile and r.base.footprint_m) else None,
        can_open_doors={"push": door and forces.get("push", 0) > 0, "pull": door and forces.get("pull", 0) > 0},
        max_push_force_n=float(forces.get("push", 0.0)), max_pull_force_n=float(forces.get("pull", 0.0)),
        primitives=prims, sensors=[f"{s.model} ({s.id})" for s in r.sensors],
        notes=r.provenance.notes, verified=r.provenance.verified, aliases=aliases)


def manifest_for(r: RobotResume, registry=None, catalog=None) -> Manifest:
    """Manifest with the skills the environment's policy registry binds to this robot (bound policy must exist)."""
    extra = []
    if registry is not None:
        avail = registry.skills_for(r, catalog)
        return manifest_from_resume(r, avail, catalog, only=avail)
    return manifest_from_resume(r, extra, catalog)


def generate_manifests(resumes: Optional[Dict[str, RobotResume]] = None) -> Dict[str, Manifest]:
    return {k: manifest_from_resume(v) for k, v in (resumes or load_resumes()).items()}


MANIFESTS: Dict[str, Manifest] = generate_manifests()
