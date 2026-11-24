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
$rules
$loop_note
Return STRICT JSON ONLY:
{"plan": [{"step": 1, "action": "<primitive>", "target": "<id or null>", "args": {}, "reasoning": "..."}], "ledger_updates": [{"task": "<task id>", "step": "<step name>", "status": "in_progress|done_verified|blocked", "evidence": ["..."]}], "assumptions": ["..."], "warnings": ["..."]}
""")


# Planner rule sets. "main" is the pre-e2e main text (the default on integration/strategy-plan; see DEFAULT_RULES). "e2e_v3" is the prompt v3 rule text from integration/agentic-memory-e2e
# cb562cd (developed on that branch's own DEV set), selectable here as a FIXED base for the strategy experiments
# (docs/strategies/plan_PREREG.md amendment 1); it is not one of the compared conditions and main's default is unchanged.
RULES = {"main": """1. ONLY use actions from the available primitives list.
2. Reference objects, people and places by their entity ID: the id in square brackets in memory text (also the "subject"/"object" fields). Never use a "fact" id (f1, f2, ...) as a target.
3. Use properties (locked, door state, contents, held_by, occupied_by) to decide WHETHER to act and which action to use.
4. If an action failed on an object (history), do NOT retry a similar action on the same object - adapt.
5. A person's location from memory may be stale: if it was observed long ago, plan to verify it or ask the robot that observed it.
6. If a step needs a capability you lack, use request_help if available, or state it in warnings.
7. The goal is achieved once its literal request is satisfied. If it is already achieved, return an EMPTY plan.""",
         "e2e_v3": """1. ONLY use actions from the available primitives list.
2. Reference objects, people and places by their entity ID: the id in square brackets in memory text (also the "subject"/"object" fields), or an id named in the goal or your state. Never invent an id and never use a "fact" id (f1, f2, ...) as a target.
3. Arguments: "target" is the primitive's FIRST listed param (pick, place, carry, handover: the object; press: the device; navigate_to, inspect, move_arm_to: the entity). Every other param goes in "args" by its name, e.g. place: target = the object, args {"target": "<surface id>"}; carry: target = the object, args {"dest": "<place id>"}.
4. Each primitive is a complete skill that includes its own approach and grasp motion: do not add move_arm_to before pick, place or press when the object is within reach according to memory.
5. Memory that blocks an action is binding: do NOT try to open or pass a door that memory says is locked, and do NOT pick an object that memory says is held by another robot. Use request_help (or report) instead, or return an empty plan with a warning.
6. Use properties (locked, door state, contents, held_by, occupied_by) to decide WHETHER to act and which action to use.
7. If an action failed on an object (history), do NOT retry a similar action on the same object - adapt.
8. A person's location from memory may be stale: if it was observed long ago, plan to verify it or ask the robot that observed it.
9. If a step needs a capability you lack, use request_help if available, or state it in warnings.
10. If the goal says "Do exactly", the plan is exactly that action with that target and args (after any "First:" steps it lists).
11. The goal is achieved once its literal request is satisfied. If it is already achieved, return an EMPTY plan."""}
RULES_TAIL = {"main": "", "e2e_v3": "\n" + 'Keep every "reasoning", assumption and warning to one short sentence (long replies are cut off and then rejected).'}
# Integration (thesis-system): integration/agentic-memory-e2e accepted the v3 rules as the planner default (D eval 19/36 ->
# 23/36, 0 JSON failures), so the integrated default is "e2e_v3" (byte-identical to that branch's prompt). "main" stays
# selectable as the pre-e2e rule text the strategy experiments compare against.
DEFAULT_RULES = "e2e_v3"

# S10 (docs/strategies/plan.md): the loop note tells the planner how its plan is used. EVERY_STEP is main's text.
LOOP_NOTE_EVERY_STEP = "You are called repeatedly in a closed loop: the system executes the FIRST step, then calls you again with updated memory."
LOOP_NOTE_QUEUED = ("The system executes your plan steps IN ORDER and calls you again only when a step fails or is not executed, when the "
                    "relevant world state changes unexpectedly, or when the plan is used up. Return the COMPLETE remaining plan to reach the goal.")


def build_prompt(manifest, goal: str, history: List[Dict[str, Any]], facts: List[Dict[str, Any]], ledger: Dict[str, Any], frames: List[Dict[str, Any]],
                 self_state: str = "unknown", loop_note: str = LOOP_NOTE_EVERY_STEP, memory_text: Optional[str] = None,
                 rules: str = DEFAULT_RULES) -> str:
    """memory_text (S11 'generated reference'): replaces the retrieved-facts JSON with that text. Default: facts JSON (main)."""
    hist = "\n".join(f"{i + 1}. {h.get('action')} {h.get('target') or ''} -> {'SUCCESS' if h.get('success') else 'FAILED'}"
                     + (f" ({h.get('failure_reason')})" if h.get("failure_reason") else "") for i, h in enumerate(history)) or "(none)"
    prims = "\n".join(f"- {k}: {v}" for k, v in manifest.primitives.items())
    fr = "\n".join(f"- frame {r['frame_id'][:12]} from {r.get('robot')} ({r.get('trigger')}): {r.get('reason')}" for r in frames) or "(none)"
    return TASK_PLANNER_PROMPT.substitute(robot=manifest.robot, goal=goal, history=hist, limits=manifest.limits_text(), primitives=prims,
                                          facts=memory_text if memory_text is not None else json.dumps(facts, indent=0, default=str)[:12000], ledger=json.dumps(ledger, default=str)[:3000], frames=fr,
                                          self_state=self_state, loop_note=loop_note + RULES_TAIL[rules], rules=RULES[rules])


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
Return STRICT JSON ONLY: {"done": true|false, "evidence": ["<fact id>", ...], "missing": "<one short sentence: what is not yet shown, or empty>"}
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
