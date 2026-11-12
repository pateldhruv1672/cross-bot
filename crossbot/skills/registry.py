"""Policy registry: binds (robot, skill) to a concrete implementation for ONE environment pack.

A registry file (configs/skills/registries/<pack>.yaml) has three parts:
  policies:  key -> implementation (classical controller or VLA policy: backend, endpoint, checkpoint, data config,
             status, applies_to). Swapping a policy = editing this entry; no code changes.
  bindings:  robot -> {skill: key}. Adds or overrides the bindings a robot resume ships with (resume skills[].policy).
  defaults:  skill -> [keys]. Embodiment-generic implementations (Nav2 waypoint following, the perception pipeline,
             cross-embodiment VLAs such as Cloak) used when a robot has no specific binding, if the robot satisfies the
             policy's applies_to. This is what lets a robot onboarded with only a resume get working skills.
`include:` merges shared files (e.g. common.yaml with locomotion/navigation) before the file's own entries.
Every binding is checked against the skill catalog requirements and the robot resume before it is used, so a registry
cannot give a skill to a body that lacks the hardware (see crossbot.core.capability).
"""
from __future__ import annotations
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

REPO = Path(__file__).resolve().parents[2]
KEY_RE = r"^[a-z0-9_]+(/[a-z0-9_.\-]+)+$"
STATUS = ("verified_hw", "verified_sim", "implemented", "untrained", "planned")


class PolicyImpl(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["classical", "vla", "scripted", "teleop", "code_policy"]   # code_policy: LLM-written fallback (crossbot.fallback)
    backend: str                                   # nav2 | wbc_ik | curobo | openpi | gr00t | cloak | sport_mode | ...
    embodiment: Optional[str] = None               # robot id this policy was built/trained for
    endpoint: Optional[str] = None                 # e.g. ws://host:port of a policy endpoint, or a ROS action name
    checkpoint: Optional[str] = None
    data_config: Optional[str] = None
    config: Dict[str, Any] = Field(default_factory=dict)
    status: Literal["verified_hw", "verified_sim", "implemented", "untrained", "planned"]
    applies_to: Dict[str, List[str]] = Field(default_factory=dict)   # base_type / end_effector / sensor_kind -> allowed
    evidence: Optional[str] = None                 # where the status is established (doc, commit, run)
    notes: str = ""


class PolicyRegistry(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_: Literal["crossbot.policy_registry/v1"] = Field(alias="schema")
    name: str
    env_pack: Optional[str] = None
    include: List[str] = Field(default_factory=list)
    policies: Dict[str, PolicyImpl] = Field(default_factory=dict)
    bindings: Dict[str, Dict[str, str]] = Field(default_factory=dict)
    defaults: Dict[str, List[str]] = Field(default_factory=dict)
    source: Optional[str] = None

    @field_validator("policies")
    @classmethod
    def _keys(cls, v):
        import re
        bad = [k for k in v if not re.match(KEY_RE, k)]
        if bad:
            raise ValueError(f"policy keys must look like '<robot_or_family>/<skill>[/<variant>]': {bad}")
        return v

    def binding(self, resume, skill: str) -> Tuple[Optional[str], str]:
        """registry key for (robot, skill) and where it came from ('registry' | 'resume'), or (None, reason)."""
        rid = resume.identity.id
        if skill in self.bindings.get(rid, {}):
            return self.bindings[rid][skill], "registry"
        offer = resume.skill(skill)
        if offer is not None and offer.policy:
            return offer.policy, "resume"
        return None, f"{rid} has no binding for {skill} (not in its resume, not in registry {self.name})"

    @staticmethod
    def applicable(impl: PolicyImpl, resume) -> List[str]:
        """Reasons the policy cannot drive this body (empty = applicable)."""
        why, a = [], impl.applies_to or {}
        if a.get("base_type") and resume.base.type not in a["base_type"]:
            why.append(f"base {resume.base.type} not in {a['base_type']}")
        if a.get("end_effector") and not any(x.end_effector.type in a["end_effector"] for x in resume.arms):
            why.append(f"end-effector not in {a['end_effector']}")
        if a.get("sensor_kind") and not set(a["sensor_kind"]) & set(resume.sensor_kinds()):
            why.append(f"no sensor of kind {a['sensor_kind']}")
        return why

    def resolve(self, resume, skill: str) -> Tuple[Optional[str], Optional[PolicyImpl], str]:
        """(key, implementation, source) with source in registry|resume|default; implementation None -> reason."""
        key, src = self.binding(resume, skill)
        reasons = []
        if key is not None:
            impl = self.policies.get(key)
            if impl is not None:
                bad = self.applicable(impl, resume)
                if not bad:
                    return key, impl, src
                reasons.append(f"policy {key} does not apply to {resume.identity.id}: {'; '.join(bad)}")
            else:
                reasons.append(f"policy key {key!r} ({src} binding) is not registered in {self.name}")
        else:
            reasons.append(src)
        for dk in self.defaults.get(skill, []):
            impl = self.policies.get(dk)
            if impl is not None and not self.applicable(impl, resume):
                return dk, impl, "default"
        if self.defaults.get(skill):
            reasons.append(f"no applicable default for {skill} ({', '.join(self.defaults[skill])})")
        return key, None, "; ".join(reasons)

    def skills_for(self, resume, catalog=None) -> List[str]:
        """Skills this robot can run in this environment: every catalog skill whose hardware requirements the resume
        meets and for which a policy resolves (resume offer, registry binding, or an applicable default)."""
        from .catalog import load_catalog
        from ..core.capability import hardware_gaps
        cat = catalog or load_catalog()
        return sorted(n for n, spec in cat.skills.items()
                      if not hardware_gaps(resume, spec) and self.resolve(resume, n)[1] is not None)

    def to_public(self) -> Dict[str, Any]:
        return self.model_dump(by_alias=True, exclude_none=True)


def _merge(base: Dict[str, Any], top: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(base)
    out["policies"] = {**base.get("policies", {}), **(top.get("policies") or {})}
    b = {r: dict(m) for r, m in (base.get("bindings") or {}).items()}
    for r, m in (top.get("bindings") or {}).items():
        b.setdefault(r, {}).update(m or {})
    out["bindings"] = b
    out["defaults"] = {**base.get("defaults", {}), **(top.get("defaults") or {})}
    for k, v in top.items():
        if k not in ("policies", "bindings", "include", "defaults"):
            out[k] = v
    return out


def _read(path: Path, seen=()) -> Dict[str, Any]:
    raw = yaml.safe_load(open(path)) or {}
    acc: Dict[str, Any] = {"policies": {}, "bindings": {}, "defaults": {}}
    for inc in raw.get("include", []) or []:
        p = (path.parent / inc).resolve()
        if p in seen:
            raise ValueError(f"registry include cycle at {p}")
        acc = _merge(acc, _read(p, seen + (p,)))
    return _merge(acc, raw)


@lru_cache(maxsize=32)
def _load(path: str) -> PolicyRegistry:
    d = _read(Path(path))
    d.pop("include", None)
    d["source"] = str(Path(path).resolve().relative_to(REPO)) if str(Path(path).resolve()).startswith(str(REPO)) else str(path)
    return PolicyRegistry.model_validate(d)


def load_registry(path_or_pack: str) -> PolicyRegistry:
    p = Path(path_or_pack)
    if not p.suffix:
        p = REPO / "configs" / "skills" / "registries" / f"{path_or_pack}.yaml"
    elif not p.is_absolute():
        p = REPO / p
    return _load(str(p))
