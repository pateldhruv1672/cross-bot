"""Interactive-navigation task planner (MessyNav Sec. 4.2, App. B.3), prompt adapted (CC BY 4.0).
Reads the affordance labels + current image and returns a structured plan over the robot's own primitives.
Primitives and limits come from the manifest, so Go2 (no arm) can only avoid or request help, while G1 can pick/swipe.
"""
from __future__ import annotations
import json, re
from string import Template
from typing import Any, Dict, List

NAV_PLANNER_PROMPT = Template(r"""You are a robot task planner for robot "$robot".
The robot constraints:
$limits
Analyze the image and use the detected object properties to plan your actions.
LOOK AT THE IMAGE CAREFULLY to assess FREE SPACE and use this information to inform your planning. The image is the front-facing view from the robot's perspective.
TASK: $task
DETECTED OBJECT PROPERTIES (from Stage 1):
$props
MEMORY (shared scene graph view for this robot; includes other robots' observations, door states and people):
$memory
Based on these properties, decide your interaction strategy:
- INTERACTIVE + SAFE: can be moved with this robot's primitives
- NON-INTERACTIVE + FRAGILE/IMMOVABLE: must avoid and keep a safe distance
- A door that is locked in memory cannot be opened; plan another route or request help.
AVAILABLE PRIMITIVES (you may ONLY use these):
$primitives
NAVIGATION: positions are world-frame [x, y] in metres. move_to calls a navigation planner that avoids obstacles: do NOT give intermediate waypoints. Stand about 0.6 m from objects you manipulate.
PLANNING GUIDELINES: only interact with objects that necessarily block the path; respect fragile/hazardous classifications; if the robot cannot clear a blocking object, use request_help when available.
Respond with ONLY a JSON object in this exact format:
{"reasoning": "...", "geometric_analysis": "...", "interaction_modes": {"object_name": "pick_or_swipe_or_avoid_or_help"}, "property_overrides": ["..."], "plan": [{"action": "<primitive>", "args": {...}}]}
""")


def build_prompt(manifest, task: str, props: Dict[str, Any], memory: Dict[str, Any]) -> str:
    prims = "\n".join(f"- {k}: {v}" for k, v in manifest.primitives.items())
    return NAV_PLANNER_PROMPT.substitute(robot=manifest.robot, limits=manifest.limits_text(), task=task, props=json.dumps(props, indent=1),
                                         memory=json.dumps(memory, default=str)[:6000], primitives=prims)


def validate_plan(plan: List[Dict[str, Any]], manifest) -> List[Dict[str, Any]]:
    """Drop steps using primitives this robot does not have (never execute a hallucinated skill)."""
    return [s for s in plan if isinstance(s, dict) and s.get("action") in manifest.primitives]
