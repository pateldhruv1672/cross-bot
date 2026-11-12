"""Closed-loop task planner prompt (MessyMem Sec. 3.4 / App. B.3 real-world planner), adapted (CC BY 4.0).
Called every step; only the FIRST step of the returned plan is executed, then memory is updated and it is called
again. Memory arrives as GraphRAG-retrieved facts from the shared canvas, each with provenance and, for other
robots' body-conditioned evidence, an applies_to_you verdict."""
from __future__ import annotations
import json
from string import Template
from typing import Any, Dict, List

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
2. Reference objects, people and places by their entity ID: the id in square brackets in memory text (also the "subject"/"object" fields), or an id named in the goal or your state. Never invent an id and never use a "fact" id (f1, f2, ...) as a target.
3. Arguments: "target" is the primitive's FIRST listed param (pick, place, carry, handover: the object; press: the device; navigate_to, inspect, move_arm_to: the entity). Every other param goes in "args" by its name, e.g. place: target = the object, args {"target": "<surface id>"}; carry: target = the object, args {"dest": "<place id>"}.
4. Each primitive is a complete skill that includes its own approach and grasp motion: do not add move_arm_to before pick, place or press when the object is within reach according to memory.
5. Memory that blocks an action is binding: do NOT try to open or pass a door that memory says is locked, and do NOT pick an object that memory says is held by another robot. Use request_help (or report) instead, or return an empty plan with a warning.
6. Use properties (locked, door state, contents, held_by, occupied_by) to decide WHETHER to act and which action to use.
7. If an action failed on an object (history), do NOT retry a similar action on the same object - adapt.
8. A person's location from memory may be stale: if it was observed long ago, plan to verify it or ask the robot that observed it.
9. If a step needs a capability you lack, use request_help if available, or state it in warnings.
10. If the goal says "Do exactly", the plan is exactly that action with that target and args (after any "First:" steps it lists).
11. The goal is achieved once its literal request is satisfied. If it is already achieved, return an EMPTY plan.
You are called repeatedly in a closed loop: the system executes the FIRST step, then calls you again with updated memory.
Keep every "reasoning", assumption and warning to one short sentence (long replies are cut off and then rejected).
Return STRICT JSON ONLY:
{"plan": [{"step": 1, "action": "<primitive>", "target": "<id or null>", "args": {}, "reasoning": "..."}], "ledger_updates": [{"task": "<task id>", "step": "<step name>", "status": "in_progress|done_verified|blocked", "evidence": ["..."]}], "assumptions": ["..."], "warnings": ["..."]}
""")


def build_prompt(manifest, goal: str, history: List[Dict[str, Any]], facts: List[Dict[str, Any]], ledger: Dict[str, Any], frames: List[Dict[str, Any]],
                 self_state: str = "unknown") -> str:
    hist = "\n".join(f"{i + 1}. {h.get('action')} {h.get('target') or ''} -> {'SUCCESS' if h.get('success') else 'FAILED'}"
                     + (f" ({h.get('failure_reason')})" if h.get("failure_reason") else "") for i, h in enumerate(history)) or "(none)"
    prims = "\n".join(f"- {k}: {v}" for k, v in manifest.primitives.items())
    fr = "\n".join(f"- frame {r['frame_id'][:12]} from {r.get('robot')} ({r.get('trigger')}): {r.get('reason')}" for r in frames) or "(none)"
    return TASK_PLANNER_PROMPT.substitute(robot=manifest.robot, goal=goal, history=hist, limits=manifest.limits_text(), primitives=prims,
                                          facts=json.dumps(facts, indent=0, default=str)[:12000], ledger=json.dumps(ledger, default=str)[:3000], frames=fr,
                                          self_state=self_state)
