"""Typed, serializable cross-embodiment skill contracts."""
from dataclasses import dataclass, field, asdict
from typing import Any

SKILLS = frozenset({"locate_object", "inspect_object", "pick_object", "place_object", "navigate_to", "report_limitation"})


@dataclass(frozen=True)
class Skill:
    name: str
    object_id: str | None = None
    target_id: str | None = None
    parameters: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict) -> "Skill":
        if data.get("name") not in SKILLS:
            raise ValueError(f"Unknown skill: {data.get('name')}")
        return cls(name=data["name"], object_id=data.get("object_id"),
                   target_id=data.get("target_id"), parameters=data.get("parameters", {}))

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class SkillResult:
    success: bool
    code: str
    observations: dict[str, Any] = field(default_factory=dict)
    duration_s: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Task:
    task_id: str
    instruction: str
    goal: str
    object_id: str
    target_id: str | None = None

    @classmethod
    def from_dict(cls, data: dict) -> "Task":
        if data["goal"] not in {"pick_place", "inspect", "navigate"}:
            raise ValueError("goal must be pick_place, inspect, or navigate")
        return cls(**data)

    def to_dict(self) -> dict:
        return asdict(self)
