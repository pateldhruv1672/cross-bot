"""Task graph: parameterised skill steps with dependencies and late-bound variables ($name) resolved from memory."""
from __future__ import annotations
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

VAR = re.compile(r"\$([A-Za-z_][A-Za-z0-9_]*)")


@dataclass
class TaskStep:
    id: str
    skill: str
    params: Dict[str, Any]
    after: List[str] = field(default_factory=list)
    prefer: List[str] = field(default_factory=list)


@dataclass
class TaskGraph:
    task_id: str
    goal: str
    template: Optional[str]
    params: Dict[str, Any]
    bindings: Dict[str, Dict[str, str]]          # var -> {query, after}
    steps: List[TaskStep]
    success: List[str]
    source: str = "template"                      # template | llm_template | llm_custom

    def step(self, sid: str) -> TaskStep:
        return next(s for s in self.steps if s.id == sid)

    def topo(self) -> List[TaskStep]:
        done, out = set(), []
        pending = list(self.steps)
        while pending:
            ready = [s for s in pending if all(a in done for a in s.after)]
            if not ready:
                raise ValueError(f"task graph has a cycle among {[s.id for s in pending]}")
            for s in ready:
                out.append(s); done.add(s.id); pending.remove(s)
        return out

    def dependents(self, sid: str) -> List[TaskStep]:
        return [s for s in self.steps if sid in s.after]

    def to_dict(self) -> Dict[str, Any]:
        return {"task_id": self.task_id, "goal": self.goal, "template": self.template, "source": self.source, "params": self.params,
                "bindings": self.bindings, "steps": [s.__dict__ for s in self.steps], "success": self.success}


def substitute(v: Any, env: Dict[str, Any]) -> Any:
    if isinstance(v, str):
        m = VAR.fullmatch(v)
        if m and m.group(1) in env:
            return env[m.group(1)]
        return VAR.sub(lambda mm: str(env.get(mm.group(1), mm.group(0))), v)
    if isinstance(v, list):
        return [substitute(x, env) for x in v]
    if isinstance(v, dict):
        return {k: substitute(x, env) for k, x in v.items()}
    return v


def unresolved(v: Any) -> List[str]:
    if isinstance(v, str):
        return VAR.findall(v)
    if isinstance(v, list):
        return [x for y in v for x in unresolved(y)]
    if isinstance(v, dict):
        return [x for y in v.values() for x in unresolved(y)]
    return []


def instantiate(pack, template: str, params: Optional[Dict[str, Any]] = None, goal: str = "", task_id: Optional[str] = None) -> TaskGraph:
    t = pack.tasks[template]
    p = {k: d.get("default") for k, d in t.params.items()}
    p.update({k: v for k, v in (params or {}).items() if v is not None})
    missing = [k for k, v in p.items() if v is None]
    if missing:
        raise ValueError(f"task {template}: missing parameters {missing}")
    steps = [TaskStep(s.id, s.skill, substitute(s.params, p), list(s.after), list(s.prefer)) for s in t.steps]
    return TaskGraph(task_id or template, goal or t.description, template, p,
                     {k: {"query": substitute(b.query, p), "after": b.after} for k, b in t.bindings.items()}, steps,
                     [substitute(c, p) for c in t.success])
