"""Closed-loop task planner prompt (MessyMem Sec. 3.4 / App. B.3 real-world planner), adapted (CC BY 4.0).
Called every step; only the FIRST step of the returned plan is executed, then memory is updated and it is called
again. Memory arrives as GraphRAG-retrieved facts from the shared canvas, each with provenance and, for other
robots' body-conditioned evidence, an applies_to_you verdict."""
from __future__ import annotations
import json
from string import Template
from typing import Any, Dict, List, Optional

TASK_PLANNER_PROMPT = Template(r"""You are a task planner for robot "$robot".
Goal: "$goal"
Your current state (from your own localization and grippers): $self_state
Execution history (prior attempts in order, each with SUCCESS/FAILED status):
$history
Robot physical constraints:
$limits
Available primitives (you may ONLY use these):
$primitives
Memory retrieved for this goal (shared by all robots; "by" is the robot that observed it; "current": false means it is an older, superseded fact; body-conditioned evidence from another robot carries "applies_to_you" - do not assume another body's failure or success applies to you unless it says likely_same_for_you):
$facts
Shared task progress (steps already verified by any robot do not need to be redone; continue from the first step not done):
$ledger
Retrieved memory frames (attached as images after the current view):
$frames
You are also given an image showing the current view (if available).
Rules:
1. ONLY use actions from the available primitives list.
2. Reference objects, people and places by their entity ID: the id in square brackets in memory text (also the "subject"/"object" fields). Never use a "fact" id (f1, f2, ...) as a target.
3. Use properties (locked, door state, contents, held_by, occupied_by) to decide WHETHER to act and which action to use.
4. If an action failed on an object (history), do NOT retry a similar action on the same object - adapt.
5. A person's location from memory may be stale: if it was observed long ago, plan to verify it or ask the robot that observed it.
6. If a step needs a capability you lack, use request_help if available, or state it in warnings.
7. The goal is achieved once its literal request is satisfied. If it is already achieved, return an EMPTY plan.
$loop_note
Return STRICT JSON ONLY:
{"plan": [{"step": 1, "action": "<primitive>", "target": "<id or null>", "args": {}, "reasoning": "..."}], "ledger_updates": [{"task": "<task id>", "step": "<step name>", "status": "in_progress|done_verified|blocked", "evidence": ["..."]}], "assumptions": ["..."], "warnings": ["..."]}
""")


# S10 (docs/strategies/plan.md): the loop note tells the planner how its plan is used. EVERY_STEP is main's text.
LOOP_NOTE_EVERY_STEP = "You are called repeatedly in a closed loop: the system executes the FIRST step, then calls you again with updated memory."
LOOP_NOTE_QUEUED = ("The system executes your plan steps IN ORDER and calls you again only when a step fails or is not executed, when the "
                    "relevant world state changes unexpectedly, or when the plan is used up. Return the COMPLETE remaining plan to reach the goal.")


def build_prompt(manifest, goal: str, history: List[Dict[str, Any]], facts: List[Dict[str, Any]], ledger: Dict[str, Any], frames: List[Dict[str, Any]],
                 self_state: str = "unknown", loop_note: str = LOOP_NOTE_EVERY_STEP, memory_text: Optional[str] = None) -> str:
    """memory_text (S11 'generated reference'): replaces the retrieved-facts JSON with that text. Default: facts JSON (main)."""
    hist = "\n".join(f"{i + 1}. {h.get('action')} {h.get('target') or ''} -> {'SUCCESS' if h.get('success') else 'FAILED'}"
                     + (f" ({h.get('failure_reason')})" if h.get("failure_reason") else "") for i, h in enumerate(history)) or "(none)"
    prims = "\n".join(f"- {k}: {v}" for k, v in manifest.primitives.items())
    fr = "\n".join(f"- frame {r['frame_id'][:12]} from {r.get('robot')} ({r.get('trigger')}): {r.get('reason')}" for r in frames) or "(none)"
    return TASK_PLANNER_PROMPT.substitute(robot=manifest.robot, goal=goal, history=hist, limits=manifest.limits_text(), primitives=prims,
                                          facts=memory_text if memory_text is not None else json.dumps(facts, indent=0, default=str)[:12000], ledger=json.dumps(ledger, default=str)[:3000], frames=fr,
                                          self_state=self_state, loop_note=loop_note)


# ---------------- S10 completion detector / S11 generated reference (docs/strategies/plan.md) ----------------
COMPLETION_PROMPT = Template(r"""You check whether robot "$robot" has ACHIEVED its goal. You do not plan.
Goal: "$goal"
Robot state (own localization and grippers): $self_state
Execution history (in order):
$history
Memory (current facts unless "current": false):
$facts
The goal is achieved only if its literal request is satisfied NOW according to the memory above. Successful actions alone are not proof:
cite the fact ids ("fact" field) that show each part of the goal holds. If anything is missing or uncertain, answer done=false.
Return STRICT JSON ONLY: {"done": true|false, "evidence": ["<fact id>", ...], "missing": "<what is not yet shown, or empty>"}
""")

REFERENCE_PROMPT = Template(r"""Write a short REFERENCE for robot "$robot" that is about to plan for the goal below. Use ONLY the memory facts given.
Goal: "$goal"
Memory facts (shared by all robots; "by" = observer; "current": false = superseded):
$facts
Write at most 120 words of plain statements relevant to the goal: where the relevant objects, people and places are now, their states,
what has already been done, and anything stale or uncertain. Keep entity ids in square brackets, e.g. [table_b]. Do not propose actions.
Return STRICT JSON ONLY: {"reference": "<text>"}
""")


def _history_text(history: List[Dict[str, Any]]) -> str:
    return "\n".join(f"{i + 1}. {h.get('action')} {h.get('target') or ''} -> {'SUCCESS' if h.get('success') else 'FAILED'}"
                     + (f" ({h.get('failure_reason')})" if h.get("failure_reason") else "") for i, h in enumerate(history)) or "(none)"


def build_completion_prompt(manifest, goal: str, history: List[Dict[str, Any]], facts: List[Dict[str, Any]], self_state: str = "unknown",
                            memory_text: Optional[str] = None) -> str:
    return COMPLETION_PROMPT.substitute(robot=manifest.robot, goal=goal, self_state=self_state, history=_history_text(history),
                                        facts=memory_text if memory_text is not None else json.dumps(facts, indent=0, default=str)[:12000])


def build_reference_prompt(manifest, goal: str, facts: List[Dict[str, Any]]) -> str:
    return REFERENCE_PROMPT.substitute(robot=manifest.robot, goal=goal, facts=json.dumps(facts, indent=0, default=str)[:12000])
