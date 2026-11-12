"""Goal -> task graph. The LLM chooses and parameterises a task from the environment pack's task library (or composes
steps from the skill catalog); the result is validated against the catalog and the pack before anything runs.
ScriptedDecomposer does the same without a model (unit tests)."""
from __future__ import annotations
import json
from typing import Any, Dict, List, Optional, Tuple

from .graph import TaskGraph, TaskStep, instantiate, unresolved

PROMPT = """You decompose a goal for a team of robots into a task from a task library.
Goal: "{goal}"
Task library (choose ONE id and fill its parameters; parameters you do not set use the default):
{library}
Known entity ids by type (use these exact ids for parameter values):
{entities}
Skills every task step must come from:
{skills}
Set a parameter ONLY if the goal names that thing; otherwise leave it out (the default is used). Never pick parts that
are installed somewhere as spares or targets unless the goal says so.
Return STRICT JSON (short; no explanation outside JSON): {{"task": "<task id or null>", "params": {{"<name>": "<entity id>"}}, "reasoning": "<one sentence>",
 "steps": []}}
Use "steps" ONLY if no library task fits; then give [{{"id": "...", "skill": "<skill>", "params": {{...}}, "after": ["..."]}}].
"""


class ScriptedDecomposer:
    """choose(goal) -> (template, params). Default: the first task whose examples or id appear in the goal, else the only one."""
    def __init__(self, choose=None):
        self.choose = choose
        self.calls: List[Dict[str, Any]] = []

    def decompose(self, goal: str, pack, catalog, task_id: Optional[str] = None) -> Tuple[TaskGraph, Dict[str, Any]]:
        if self.choose:
            tpl, params = self.choose(goal)
        else:
            tpl = next((k for k, t in pack.tasks.items() if k in goal or any(e.lower() in goal.lower() for e in t.examples)), next(iter(pack.tasks)))
            params = {}
        g = instantiate(pack, tpl, params, goal, task_id)
        g.source = "template"
        info = {"decomposer": "scripted", "template": tpl, "params": g.params}
        self.calls.append(info)
        return g, info


class LLMDecomposer:
    def __init__(self, llm, max_entities_per_type: int = 40):
        self.llm, self.k = llm, max_entities_per_type

    def prompt(self, goal: str, pack, catalog) -> str:
        lib = []
        for k, t in pack.tasks.items():
            ps = ", ".join(f"{n}: {d.get('type')} (default {d.get('default')})" for n, d in t.params.items())
            lib.append(f"- {k}: {t.description}. Params: {ps or 'none'}. Examples: {t.examples}")
        pri = pack.load_priors()
        by: Dict[str, List[str]] = {}
        for e in pri.entities:
            by.setdefault(e.type, []).append(e.id)
        by["region"] = list(pri.regions)
        ents = "\n".join(f"- {t}: {', '.join(v[:self.k])}" + (f" ... (+{len(v) - self.k})" if len(v) > self.k else "") for t, v in sorted(by.items()))
        skills = "\n".join(f"- {s.signature()}: {s.description}" for s in catalog.skills.values())
        return PROMPT.format(goal=goal, library="\n".join(lib), entities=ents, skills=skills)

    def decompose(self, goal: str, pack, catalog, task_id: Optional[str] = None) -> Tuple[TaskGraph, Dict[str, Any]]:
        p = self.prompt(goal, pack, catalog)
        out = self.llm.json(p, kind="decompose")
        info = {"decomposer": "llm", "raw": out}
        errs = validate_choice(out, pack, catalog)
        if errs:
            info["errors"] = errs
            raise ValueError("LLM decomposition rejected: " + "; ".join(errs))
        if out.get("task"):
            params, dropped = ground_params(out.get("params") or {}, goal, pack, out["task"])
            if dropped:
                info["ungrounded_params_reverted_to_default"] = dropped
            g = instantiate(pack, out["task"], params, goal, task_id)
            g.source = "llm_template"
        else:
            steps = [TaskStep(s["id"], catalog.canonical(s["skill"]), s.get("params") or {}, s.get("after") or []) for s in out["steps"]]
            g = TaskGraph(task_id or "custom", goal, None, {}, {}, steps, [], source="llm_custom")
            g.topo()
        info.update(template=g.template, params=g.params)
        return g, info


def validate_choice(out: Dict[str, Any], pack, catalog) -> List[str]:
    errs = []
    pri = pack.load_priors()
    known = {e.id for e in pri.entities} | set(pri.regions)
    if out.get("task"):
        t = pack.tasks.get(out["task"])
        if t is None:
            return [f"unknown task {out['task']!r}; library has {sorted(pack.tasks)}"]
        for k, v in (out.get("params") or {}).items():
            if k not in t.params:
                errs.append(f"task {out['task']} has no parameter {k!r}")
            elif v is not None and t.params[k].get("type") != "string" and v not in known:
                errs.append(f"parameter {k}={v!r} is not a known entity id")
        return errs
    steps = out.get("steps") or []
    if not steps:
        return ["neither a library task nor steps"]
    for s in steps:
        c = catalog.canonical(s.get("skill"))
        if c is None:
            errs.append(f"step {s.get('id')}: unknown skill {s.get('skill')!r}"); continue
        spec = catalog.skills[c]
        for k in spec.params:
            if k not in (s.get("params") or {}):
                errs.append(f"step {s.get('id')}: {c} needs parameter {k}")
        for k, v in (s.get("params") or {}).items():
            vals = v if isinstance(v, list) else [v]
            if spec.params.get(k) not in (None, "string") and any(x not in known and not unresolved(x) for x in vals):
                errs.append(f"step {s.get('id')}: {k}={v!r} unknown entity")
    return errs


def ground_params(params: Dict[str, Any], goal: str, pack, task: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Keep an LLM-chosen parameter only if the goal mentions it (id or label words); otherwise revert to the
    task default. Prevents the planner from inventing targets (e.g. a part that is installed elsewhere)."""
    t = pack.tasks[task]
    labels = {e.id: e.label for e in pack.load_priors().entities}
    g = goal.lower()
    keep, dropped = {}, {}
    for k, v in params.items():
        if v is None or v == t.params.get(k, {}).get("default"):
            continue
        words = {str(v).lower(), str(v).lower().replace("_", " "), str(labels.get(v, "")).lower()}
        if any(w and w in g for w in words):
            keep[k] = v
        else:
            dropped[k] = v
    return keep, dropped
