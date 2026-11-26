"""Skill catalog: typed skill interfaces shared by every robot, policy and environment pack.

configs/skills/catalog.yaml is the single source. A skill names typed parameters, preconditions and effects (binary
facts in the memory vocabulary), a success signal and hardware requirements that are checked against robot resumes.
Implementations are NOT here: they are bound per embodiment in a policy registry (crossbot.skills.registry).
"""
from __future__ import annotations
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

REPO = Path(__file__).resolve().parents[2]
CATALOG_PATH = REPO / "configs" / "skills" / "catalog.yaml"
PARAM_TYPES = ("entity", "object", "place", "door", "robot", "slot", "device", "string", "entity_list")
DERIVED = {"reach", "sees", "free_hand", "empty", "loose", "supports"}          # computed by the world/executor, never stored
_COND = re.compile(r"^\s*(not\s+)?([a-z_][a-z0-9_]*)\(\s*([^,()]+?)\s*(?:,\s*([^,()]+?)\s*)?\)\s*$")


class Cond(BaseModel):
    """pred(a[, b]); negated = 'not pred(a, b)'. Arguments are parameter names, 'self' or '*'."""
    model_config = ConfigDict(frozen=True)
    pred: str
    a: str
    b: Optional[str] = None
    negated: bool = False

    @classmethod
    def parse(cls, text: str) -> "Cond":
        m = _COND.match(text)
        if not m:
            raise ValueError(f"cannot parse condition {text!r}: expected 'pred(a, b)' or 'not pred(a, b)'")
        return cls(pred=m.group(2), a=m.group(3), b=m.group(4), negated=bool(m.group(1)))

    @property
    def derived(self) -> bool:
        return self.pred in DERIVED

    def bind(self, params: Dict[str, Any], robot: str) -> Tuple[str, Any, Any]:
        def v(x):
            if x is None or x == "*":
                return x
            return robot if x == "self" else params.get(x, x)
        return self.pred, v(self.a), v(self.b)

    def __str__(self):
        return ("not " if self.negated else "") + f"{self.pred}({self.a}" + (f", {self.b})" if self.b else ")")


class Requires(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mobile: Optional[bool] = None
    min_arms: int = 0
    end_effector_any: List[str] = Field(default_factory=list)
    sensor_any: List[str] = Field(default_factory=list)
    payload_of: Optional[str] = None
    door_force_of: Optional[str] = None
    fine_manipulation: Optional[bool] = None


class SkillSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = ""
    description: str
    aliases: List[str] = Field(default_factory=list)
    params: Dict[str, str] = Field(default_factory=dict)
    # optional typed parameters the planner MAY supply (never injected), e.g. pick.for_target = the entity the object is
    # picked for, so the executor can choose a grasp suited to the later placement. Not used in pre/effects.
    optional: Dict[str, str] = Field(default_factory=dict)
    requires: Requires = Field(default_factory=Requires)
    pre: List[Cond] = Field(default_factory=list)
    effects: List[Cond] = Field(default_factory=list)
    success: str = ""
    nominal_s: float = 10.0

    @field_validator("pre", "effects", mode="before")
    @classmethod
    def _parse(cls, v):
        return [Cond.parse(x) if isinstance(x, str) else x for x in (v or [])]

    @field_validator("params", "optional")
    @classmethod
    def _types(cls, v):
        bad = {k: t for k, t in v.items() if t not in PARAM_TYPES}
        if bad:
            raise ValueError(f"unknown parameter types {bad}; allowed {PARAM_TYPES}")
        return v

    @model_validator(mode="after")
    def _args_are_params(self):
        names = set(self.params) | {"self", "*"}
        for c in self.pre + self.effects:
            if c.a not in names:            # first argument must be a parameter or self; a non-parameter second one is a literal
                raise ValueError(f"skill {self.name}: condition {c} uses {c.a!r}, which is not a parameter")
        for k in ("payload_of", "door_force_of"):
            p = getattr(self.requires, k)
            if p and p not in self.params:
                raise ValueError(f"skill {self.name}: requires.{k} names unknown parameter {p!r}")
        clash = set(self.params) & set(self.optional)
        if clash:
            raise ValueError(f"skill {self.name}: {sorted(clash)} are both required and optional")
        return self

    def signature(self) -> str:
        return f"{self.name}(" + ", ".join([f"{k}: {t}" for k, t in self.params.items()] + [f"{k}?: {t}" for k, t in self.optional.items()]) + ")"

    def first_param(self) -> Optional[str]:
        return next(iter(self.params), None)


class SkillCatalog(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_: Literal["crossbot.skill_catalog/v1"] = Field(alias="schema")
    version: int
    param_types: List[str]
    skills: Dict[str, SkillSpec]

    @model_validator(mode="after")
    def _names(self):
        seen: Dict[str, str] = {}
        for n, s in self.skills.items():
            s.name = n
            for a in [n] + s.aliases:
                if a in seen:
                    raise ValueError(f"skill name/alias {a!r} used by both {seen[a]} and {n}")
                seen[a] = n
        return self

    def canonical(self, name: Optional[str]) -> Optional[str]:
        if name in self.skills:
            return name
        return next((n for n, s in self.skills.items() if name in s.aliases), None)

    def get(self, name: str) -> SkillSpec:
        c = self.canonical(name)
        if c is None:
            raise KeyError(f"unknown skill {name!r}")
        return self.skills[c]


@lru_cache(maxsize=8)
def _load(path: str) -> SkillCatalog:
    return SkillCatalog.model_validate(yaml.safe_load(open(path)))


def load_catalog(path: Optional[str] = None) -> SkillCatalog:
    return _load(str(path or CATALOG_PATH))
