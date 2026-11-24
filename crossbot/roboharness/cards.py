"""Policy cards (paper Sec. 4.3): capabilities, interface requirements, constraints, assumptions, training tasks and
execution statistics of each wrapped policy. Source cards are YAML data files (configs/roboharness/cards/...). Metadata
updates (evolution) are written to the run directory, never back to the source card.
"""
from __future__ import annotations
import copy, json, os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional
import yaml

REQUIRED = ("name", "family", "description", "interface", "capabilities", "assumptions", "constraints", "training_tasks", "impl")
FAMILIES = ("vla", "wam", "rl", "tamp", "act", "scripted", "other")


class CardError(ValueError):
    pass


@dataclass
class PolicyCard:
    data: Dict[str, Any]
    source: Optional[str] = None

    @property
    def name(self) -> str:
        return self.data["name"]

    @property
    def family(self) -> str:
        return self.data["family"]

    @property
    def subtasks(self) -> List[str]:
        return list(self.data["capabilities"].get("subtasks", []))

    @property
    def impl(self) -> Dict[str, Any]:
        return self.data["impl"]

    @property
    def exposed_params(self) -> Dict[str, Dict[str, Any]]:
        return self.data.get("exposed_params", {}) or {}

    def stats(self, subtask: Optional[str] = None) -> Dict[str, Any]:
        st = self.data.setdefault("execution_stats", {})
        if subtask is None:
            return st
        return st.setdefault(subtask, {"attempts": 0, "successes": 0})

    def can(self, subtask: str) -> bool:
        caps = self.subtasks
        return not caps or "*" in caps or subtask in caps

    def record(self, subtask: str, ok: bool, context: Optional[Dict[str, Any]] = None) -> None:
        s = self.stats(subtask); s["attempts"] += 1; s["successes"] += int(bool(ok))
        if context:
            key = "reliable_contexts" if ok else "failure_contexts"
            lst = self.data.setdefault(key, [])
            lst.append({"subtask": subtask, **context})
            del lst[:-int(self.data.get("max_context_notes", 20))]

    def to_prompt(self) -> str:
        d = {k: v for k, v in self.data.items() if k not in ("impl",)}
        return yaml.safe_dump(d, sort_keys=False, allow_unicode=True, width=120)

    def save(self, path: os.PathLike) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(yaml.safe_dump(self.data, sort_keys=False, allow_unicode=True), encoding="utf-8")

    def copy(self) -> "PolicyCard":
        return PolicyCard(copy.deepcopy(self.data), self.source)


def validate(d: Dict[str, Any], source: str = "") -> None:
    miss = [k for k in REQUIRED if k not in d]
    if miss:
        raise CardError(f"card {source or d.get('name')}: missing fields {miss}")
    if d["family"] not in FAMILIES:
        raise CardError(f"card {d['name']}: family {d['family']!r} not in {FAMILIES}")
    if not isinstance(d["capabilities"], dict) or "subtasks" not in d["capabilities"]:
        raise CardError(f"card {d['name']}: capabilities.subtasks is required (use ['*'] for any)")
    if "class" not in d["impl"]:
        raise CardError(f"card {d['name']}: impl.class is required")
    for p, spec in (d.get("exposed_params") or {}).items():
        g = spec.get("grid")
        if not g or spec.get("value") not in g:
            raise CardError(f"card {d['name']}: exposed param {p} needs a grid containing its value")


def load_card(path: os.PathLike) -> PolicyCard:
    d = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    validate(d, str(path))
    return PolicyCard(d, str(path))


def load_cards(paths: List[os.PathLike], root: Optional[os.PathLike] = None) -> Dict[str, PolicyCard]:
    out: Dict[str, PolicyCard] = {}
    for p in paths:
        pp = Path(p) if (root is None or Path(p).is_absolute()) else Path(root) / p
        c = load_card(pp)
        if c.name in out:
            raise CardError(f"duplicate card name {c.name}")
        out[c.name] = c
    return out
