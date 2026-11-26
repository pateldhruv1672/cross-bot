"""Team state: the one LangGraph state schema every robot team graph and every agent subgraph shares.

List channels use an append reducer so parallel branches (Send fan-out: executor + monitor in the same superstep) can
write to them at once. Scalar channels must be written by at most one node per superstep."""
from __future__ import annotations
import operator
from typing import Any, Dict, List, Optional, TypedDict
from typing_extensions import Annotated


def merge_dict(a: Optional[Dict[str, Any]], b: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    out = dict(a or {})
    out.update(b or {})
    return out


class TeamState(TypedDict, total=False):
    robot: str                      # robot id (resume id), e.g. xarm7_bimanual
    mode: str                       # "task" (a handover task from the log) | "duty" (no task: the planner decides standing work)
    task: Dict[str, Any]            # {task_id, kind, env, payload, token, status, required_skills, refs}
    phase: str                      # intake | claimed | accepted | running | completed | failed | declined | released | idle
    step: Dict[str, Any]            # the step under consideration {skill, params, arm, agent, why}
    plan: List[Dict[str, Any]]      # latest remaining plan from the planner (evidence only; one step executed at a time)
    reasoning: str                  # planner's last reasoning
    feedback: str                   # message for the planner's next call (veto, audit conflict, parse error ...)
    result: Dict[str, Any]          # last execution result (executor / skill worker)
    verdict: Dict[str, Any]         # last safety verdict {ok, vetoes, approval}
    planner_calls: int
    fails_in_row: int
    outcome: Dict[str, Any]         # final {status, reason, evidence}
    prediction: Dict[str, Any]      # prediction check of the step under execution (written only by the prediction_check node)
    # append-only channels (safe for parallel writers)
    history: Annotated[List[Dict[str, Any]], operator.add]       # steps: executed (with audit verdict) or rejected before execution
    route: Annotated[List[Dict[str, Any]], operator.add]         # every agent visit: {agent, role, t, note}
    vetoes: Annotated[List[Dict[str, Any]], operator.add]
    observations: Annotated[List[Dict[str, Any]], operator.add]  # monitor outputs
    audits: Annotated[List[Dict[str, Any]], operator.add]        # memory-audit records
    handovers: Annotated[List[Dict[str, Any]], operator.add]     # handover transitions this team made
    predictions: Annotated[List[Dict[str, Any]], operator.add]   # per executed step: prediction vs re-observed memory
    step_records: Annotated[List[Dict[str, Any]], operator.add]  # recovery records {skill, params, expected, observed, class, evidence, t}
    scratch: Annotated[Dict[str, Any], merge_dict]               # team-specific free-form state (merged)
