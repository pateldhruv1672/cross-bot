"""VLM affordance reasoner (MessyNav Sec. 4.1, App. B.2), prompt adapted (CC BY 4.0).
Two questions per object: CAN this robot move it (limits from the robot's capability manifest, as plain text) and
SHOULD it (damage, fragility, value, spills, intentional arrangement). Objects that function together are one unit.
Our extension: each label is written to memory as body-conditioned evidence for THIS robot (mobility/interaction),
so a G1 reading Go2's 'non-interactive chair' sees it was judged for a body with no arm."""
from __future__ import annotations
import time
from string import Template
from typing import Any, Dict, List, Tuple
from ..memory.graph import MemoryGraph

AFFORDANCE_PROMPT = Template(r"""You are analyzing a scene for a robot named "$robot".
The robot needs to understand object properties so it can manipulate the objects in order to navigate and complete its task.
TASK CONTEXT: $task
Identify all the objects in the scene and assign labels (interactive and non-interactive) based on the following criteria. Ignore the floor and walls.
An object is labeled as interactive if and only if you deem the answer is YES to both questions.
1. Can the robot physically move the object? Reason about the physical limitations of the robot.
$limits
If the answer is YES, then verify the second question:
2. Knowing the robot can move the object, should the robot be moving this object? Answer NO if any of the following are true:
- Moving the object could damage the robot or the environment
- The object is fragile, breakable, unstable, damaged, or carefully arranged
- The object could become damaged if moved
- The object is expensive or hard to replace
- The object contents could spill or create a mess if moved
- A person is using it or sitting on it
If the answer to any of the questions is NO, then the correct label is non-interactive.
Analyze all the objects that might affect robot navigation or task completion individually.
Identify any cases where two objects function together (such as a cup on a table, or a tray with cups). In these cases, treat them as a single object, create a combined name, and assign one appropriate label.
GROUNDING EXAMPLES:
- Empty wheeled chair -> interactive, safe (if the robot can push or swipe)
- Stuffed toy -> interactive, safe (if the robot can pick it up)
- Heavy desk -> non-interactive, immovable
- Chair with a person sitting on it -> non-interactive
Respond with ONLY a JSON object in this exact format:
{"object_properties": {"object_name_1": {"mobility": "interactive_or_non-interactive", "interaction": "safe_or_fragile_or_immovable"}}}
Use clear, descriptive names (e.g. "red_box", "glass_vase", "office_chair", "lab_door").
""")


def build_prompt(manifest, task: str) -> str:
    return AFFORDANCE_PROMPT.substitute(robot=manifest.robot, task=task, limits=manifest.limits_text())


def reason(vlm, manifest, task: str, image_path: str) -> Dict[str, Dict[str, str]]:
    out = vlm.json(build_prompt(manifest, task), images=[image_path] if image_path else [], kind="affordance")
    props = out.get("object_properties", {}) or {}
    if manifest.arms == 0:          # a robot with no manipulator cannot move anything, whatever the VLM said
        for v in props.values():
            if v.get("mobility") == "interactive":
                v["mobility"] = "non-interactive"; v["interaction"] = v.get("interaction", "safe"); v["overridden"] = "robot has no arm"
    return props


def ground(graph: MemoryGraph, name: str):
    """Match a free-text VLM object name to an entity by token overlap with its label/aliases."""
    import re
    toks = set(re.findall(r"[a-z0-9]+", name.lower().replace("_", " ")))
    best, score = None, 0
    for e in graph.entities.values():
        s = len(toks & set(re.findall(r"[a-z0-9]+", " ".join([e.label, *e.aliases]).lower())))
        if s > score:
            best, score = e.id, s
    return best


def record(graph: MemoryGraph, manifest, labels: Dict[str, Dict[str, str]], t: float, evidence: List[str] = None) -> Tuple[Dict[str, str], List[str]]:
    """Store affordance labels as THIS robot's body-conditioned facts (a Go2 'non-interactive' is not a G1 fact)."""
    grounded, ungrounded = {}, []
    ctx = {"robot": manifest.robot, "arms": manifest.arms, "payload_kg": manifest.payload_kg, "max_push_force_n": manifest.max_push_force_n}
    for name, lab in labels.items():
        eid = ground(graph, name)
        if eid is None:
            ungrounded.append(name); continue
        grounded[name] = eid
        for k in ("mobility", "interaction"):
            if k in lab:
                graph.assert_fact(eid, k, lab[k], t, observer=manifest.robot, confidence=0.7, source="affordance", scope="body",
                                  body=manifest.robot, capability_context=ctx, evidence=list(evidence or []))
    return grounded, ungrounded
