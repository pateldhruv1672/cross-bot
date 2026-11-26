"""Shared decision memory (Dhruv 2026-11-26 03:44): each planner's explicit, model-RETURNED rationale for a chosen step is a typed
decision record in the team Store, namespace ("decisions",), inside the run's Neo4j namespace. It is never a world fact.

Record (key = decision id "<robot>:<task>:<planner call>"):
  {kind: "decision", id, ns, robot, task, task_kind, t, action {skill, params, arm}, entities,
   rationale {text, source: "model-returned answer (reasoning + step why)", status: "unverified model rationale"},
   cited_decisions [ids the planner said it used], referenced_observations [fact ids it named, when available],
   predicted {atoms, at}          (set by the prediction check: an EXPECTATION, not an observation)
   status   decided | returned_by_check | executed
   outcome  {class, evidence, observed, t}   (set after execution + re-observation: linked, separate from the prediction)}
A rationale or a prediction never satisfies a physical precondition: preconditions, goals and safety read world facts only.
Raw thinking is never stored.

recall (read-only, planner-chosen): the planner answers {"plan": [], "recall": {"query": "...", "robot"?, "task_kind"?, "entity"?,
"skill"?, "outcome"?, "limit"?}}; the matching records of THIS namespace are listed in its next prompt with their age, whether
memory about their entities changed since, and their linked outcome. The planner decides which (if any) to use and cites them
in its step as "uses_decisions": [ids]. Nothing is injected without a request; no stage rule picks records."""
from __future__ import annotations
import json, time
from typing import Any, Dict, List, Optional

NS = ("decisions",)
FILTER_KEYS = ("robot", "task_kind", "entity", "skill", "outcome")


def decision_id(robot: str, task_id: str, call: int) -> str:
    return f"{robot}:{task_id}:{int(call):02d}"


def record(ctx, state, step: Dict[str, Any], reasoning: str, call: int) -> Dict[str, Any]:
    t = state.get("task") or {}
    known = ctx.memory_ids()
    ents = []
    for v in (step.get("params") or {}).values():
        for x in (v if isinstance(v, list) else [v]):
            if isinstance(x, str) and x in known and x not in ents:
                ents.append(x)
    why = str(step.get("why") or "").strip()
    text = (why + (" | plan reasoning: " if why and reasoning else "") + (reasoning or "")).strip()[:900]
    cited = [str(x) for x in (step.get("uses_decisions") or []) if isinstance(x, (str, int))][:8]
    obs = [str(x) for x in (step.get("observations") or step.get("evidence") or []) if isinstance(x, (str, int))][:8]
    did = decision_id(ctx.robot, t.get("task_id") or "duty", call)
    return {"kind": "decision", "id": did, "ns": getattr(ctx, "ns", None), "robot": ctx.robot, "task": t.get("task_id"), "task_kind": t.get("kind"),
            "t": time.time(), "action": {"skill": step.get("skill"), "params": step.get("params"), "arm": step.get("arm")}, "entities": ents,
            "rationale": {"text": text, "source": "model-returned answer (reasoning + step why)", "status": "unverified model rationale"},
            "cited_decisions": cited, "referenced_observations": obs, "predicted": None, "status": "decided", "outcome": None}


def put(ctx, rec: Dict[str, Any]) -> None:
    if getattr(ctx, "store", None) is None:
        ctx.journal("decision_store_unavailable", id=rec.get("id")); return
    try:
        ctx.store.put(NS, rec["id"], rec)
        ctx.journal("decision_recorded", id=rec["id"], action=rec.get("action"), cited=rec.get("cited_decisions"))
    except Exception as ex:
        ctx.journal("decision_store_error", id=rec.get("id"), error=f"{type(ex).__name__}: {str(ex)[:200]}")


def update(ctx, did: Optional[str], **fields) -> None:
    if not did or getattr(ctx, "store", None) is None:
        return
    try:
        it = ctx.store.get(NS, did)
        if it is None:
            return
        ctx.store.put(NS, did, {**it.value, **fields})
    except Exception as ex:
        ctx.journal("decision_store_error", id=did, error=f"{type(ex).__name__}: {str(ex)[:200]}")


def _changed_since(g, ents: List[str], t: float) -> List[str]:
    out = []
    for f in list(g.facts.values()):
        if float(f.valid_from) > t and (f.subject in ents or (isinstance(f.obj, str) and f.obj in ents)):
            out.append(f"{f.predicate}({f.subject}, {f.obj})")
    return out[:4]


def related_entities(v: Dict[str, Any]) -> List[str]:
    """Entities a decision is about: its step arguments, the entities whose expected effect was missing, and the entities named
    in its expected atoms (pressing the machine is about the cup it should fill)."""
    out = list(v.get("entities") or [])
    out += [e for e in ((v.get("outcome") or {}).get("affected") or []) if e not in out]
    from .predict import parse
    for s in ((v.get("predicted") or {}).get("atoms") or []):
        try:
            _, _, a, b = parse(s)
        except Exception:
            continue
        out += [x for x in (a, b) if isinstance(x, str) and x not in out]
    return out


def recall(ctx, req: Dict[str, Any]) -> Dict[str, Any]:
    """Read-only lookup over this namespace's decision records; returns {query, results: [...], note}."""
    if not isinstance(req, dict):
        return {"query": req, "results": [], "note": "recall must be an object {query, robot?, task_kind?, entity?, skill?, outcome?, limit?}"}
    if getattr(ctx, "store", None) is None:
        return {"query": req, "results": [], "note": "no shared store in this run"}
    q = [w for w in str(req.get("query") or "").lower().split() if len(w) > 1]
    lim = max(1, min(int(req.get("limit") or 5), 10))
    items = ctx.store.search(NS, limit=2000)
    g, now, rows = ctx.mem(), time.time(), []
    for it in items:
        v = it.value or {}
        if v.get("kind") != "decision":
            continue
        if req.get("robot") and v.get("robot") != req["robot"]:
            continue
        if req.get("task_kind") and v.get("task_kind") != req["task_kind"]:
            continue
        ents = related_entities(v)
        if req.get("entity") and req["entity"] not in ents:
            continue
        if req.get("skill") and (v.get("action") or {}).get("skill") != req["skill"]:
            continue
        if req.get("outcome") and ((v.get("outcome") or {}).get("class") or v.get("status")) != req["outcome"]:
            continue
        text = json.dumps({k: v.get(k) for k in ("action", "entities", "rationale", "outcome", "task_kind", "robot")}, default=str).lower()
        score = (sum(1 for w in q if w in text) / len(q)) if q else 1.0
        if q and score == 0:
            continue
        rows.append((score, float(v.get("t") or 0), v))
    rows.sort(key=lambda r: (-r[0], -r[1]))
    res = []
    for score, t, v in rows[:lim]:
        out = v.get("outcome") or {}
        res.append({"id": v.get("id"), "robot": v.get("robot"), "task_kind": v.get("task_kind"), "age_s": round(now - t, 1),
                    "action": v.get("action"), "rationale": (v.get("rationale") or {}).get("text"), "rationale_status": "unverified model rationale",
                    "expected": (v.get("predicted") or {}).get("atoms"), "status": v.get("status"),
                    "outcome": ({"class": out.get("class"), "evidence": out.get("evidence"), "observed": out.get("observed")} if out else None),
                    "memory_changed_since": _changed_since(g, related_entities(v), t)})
    ctx.journal("decision_recall", query=req, returned=[r["id"] for r in res], matched=len(rows))
    return {"query": req, "results": res, "note": f"{len(rows)} matching record(s) in this namespace; showing {len(res)}"}


def recall_text(r: Dict[str, Any]) -> str:
    lines = [f"RECALL RESULT for {json.dumps(r.get('query'), default=str)}: {r.get('note')}. These are other planners' (or your own) past "
             "decisions: expectations and model rationales, NOT observations. Only world facts count as evidence; check "
             "memory_changed_since before relying on one. Use none, some or all; cite the ids you use in your step as \"uses_decisions\"."]
    for x in r.get("results") or []:
        lines.append("- " + json.dumps(x, default=str)[:700])
    return "\n".join(lines)


PROMPT_HELP = ('\n\nSHARED DECISION MEMORY (optional, read-only): past planner decisions of every robot in this run are stored with their '
               'stated rationale, what they expected and the observed outcome. To read some before deciding, answer with an empty plan and '
               '"recall": {"query": "<words>", "robot": "<id>"?, "task_kind": "<kind>"?, "entity": "<id>"?, "skill": "<skill>"?, '
               '"outcome": "<class>"?, "limit": <n>?}; the results come in your next prompt. A recalled rationale or expectation is never '
               'evidence about the world. If you use a recalled decision, add "uses_decisions": ["<id>", ...] to your step.')
