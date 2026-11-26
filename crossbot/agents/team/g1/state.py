"""Parent graph state of the G1 team, and the output schema of each agent subgraph (an agent returns only the keys it
owns, so agents that run in the same step, e.g. Memory audit and Tray verifier after every skill, never collide).

notes and history are merged by id: a subgraph hands back its whole list, the reducer keeps each entry once."""
from __future__ import annotations

import uuid
from typing import Annotated, Any, Dict, List, Optional, TypedDict


def merge_by_id(a: List[Dict[str, Any]], b: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = {x.get("id") for x in a or []}
    return list(a or []) + [x for x in (b or []) if x.get("id") not in seen]


def msg(frm: str, text: str, **kw) -> Dict[str, Any]:
    return {"id": uuid.uuid4().hex[:12], "from": frm, "text": text, **kw}


class G1State(TypedDict, total=False):
    phase: str                                   # idle | claimed | accepted | done
    task: Optional[Dict[str, Any]]               # id, kind, token, params, env, claimed_at, accepted_at, lease_s, requested
    offers: List[Dict[str, Any]]                 # offered handover tasks this body could take (Memory audit reads the log)
    audit: Dict[str, Any]                        # latest Memory audit report (preconditions, success, staleness, conflicts)
    decision: Dict[str, Any]                     # latest Planner decision
    step: Dict[str, Any]                         # skill step being executed {skill, params}
    exec: Dict[str, Any]                         # result of the last executed skill (raw backend output included)
    nav: Dict[str, Any]                          # Navigation report of the last move
    tray: Dict[str, Any]                         # Tray verifier verdict of the last tray-related step
    audit_mode: str                              # sense | after_step
    planner_calls: int
    invalid_in_row: int
    outcome: str
    notes: Annotated[List[Dict[str, Any]], merge_by_id]       # messages from agents to the Planner
    history: Annotated[List[Dict[str, Any]], merge_by_id]     # executed skills and protocol actions, in order


class AuditOut(TypedDict, total=False):
    audit: Dict[str, Any]
    offers: List[Dict[str, Any]]
    audit_mode: str
    notes: Annotated[List[Dict[str, Any]], merge_by_id]


class TrayOut(TypedDict, total=False):
    tray: Dict[str, Any]
    notes: Annotated[List[Dict[str, Any]], merge_by_id]


class PlannerOut(TypedDict, total=False):
    decision: Dict[str, Any]
    planner_calls: int
    invalid_in_row: int
    notes: Annotated[List[Dict[str, Any]], merge_by_id]


class SafetyOut(TypedDict, total=False):
    step: Dict[str, Any]
    notes: Annotated[List[Dict[str, Any]], merge_by_id]


class NavOut(TypedDict, total=False):
    nav: Dict[str, Any]
    exec: Dict[str, Any]
    notes: Annotated[List[Dict[str, Any]], merge_by_id]
    history: Annotated[List[Dict[str, Any]], merge_by_id]
