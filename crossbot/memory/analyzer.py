"""VLM interaction analyzer (MessyMem Sec. 3.2, App. B.1), adapted for several robots.

Prompt structure and output schema follow MessyMem App. B.1 (CC BY 4.0). Changes:
  * the robot's identity and capabilities are stated, and every update is stored with them;
  * body-dependent results (accessible, pickable, pushable, a failed open with contact) are written as
    body-conditioned evidence, not world facts; 'locked' only becomes a world fact through canvas promotion;
  * the force applied (if the controller reports it) is attached, so other robots can judge transfer.
"""
from __future__ import annotations
import json, time
from string import Template
from typing import Any, Dict, List, Optional
from .graph import MemoryGraph
from .schema import scope_of

ANALYZER_PROMPT = Template(r"""You are an object belief updater for a robot. The robot is "$robot": $robot_desc
Robot capabilities relevant to this action: $capabilities
Current belief state of the target object:
$belief
The robot attempted the action: "$action" targeting $target. Applied force reported by the controller: $force.
Terminology: a "fixture" is any scene element with an interior that can be opened to reveal contents (cabinet, drawer, coffee machine lid); a door is also a fixture for openable.
You will receive THREE images: (1) full-resolution BEFORE; (2) full-resolution AFTER (the arm/body returning to rest is by design and is NOT evidence of failure); (3) a multi-camera collage of the MANIPULATION WINDOW only. Rows are different cameras ($rows) at the same timesteps; columns are time, left-to-right, BEFORE..AFTER. Use column-wise agreement across rows to disambiguate (e.g. the wrist close-up confirms whether the hand/gripper engaged the handle visible in the other view).
Use the action name to pick the analysis: MANIPULATION (compare BEFORE/AFTER to detect what moved/opened/closed/was displaced, report any revealed interior) vs INSPECTION (BEFORE/AFTER are different views of the same region; aggregate to identify contents; apparent motion is parallax).
Nearby fixture nodes (use these exact IDs in contents_updates; prior contents are a hypothesis to merge):
$nearby
Properties of interest (when the action moves/manipulates the target):
- accessible (true/false): can THIS robot reach it?
- pickable (true/false): only true if FULLY LIFTED off the surface by THIS robot.
- pushable (true/false): could THIS robot push/slide it?
- fullness (empty/partially_full/full/unknown)
- openable (true/false), distinguishing three cases:
  (a) opened (any angular change) -> openable = true, is_opened = true
  (b) no motion despite a genuine attempt with firm contact -> set openable=false with failure_reason "no_motion_despite_contact" (locked, stuck, or too heavy for this robot)
  (c) the attempt failed without firm contact -> failure_reason "failed_grasp", do NOT update openable
Procedure to separate (b) from (c): scan the wrist/close-up row across ALL columns - a close-up of the handle/door face means contact -> (b). Else scan the other rows for the hand/jaws CLOSED ON the handle -> (b). Only if BOTH find zero contact evidence -> (c). If ambiguous, PREFER (b).
Analysis: (1) PHYSICAL CHANGE - track the target across collage frames. (2) VISIBLE CONTENTS - objects visibly INSIDE any revealed interior, one contents_updates entry per fixture using the exact ID; empty list if no interior is visible.
Task success (by intent): push/slide -> target visibly displaced; pick/lift -> FULLY LIFTED; open/close -> fixture in the requested state in AFTER; place -> object resting at the target; inspection -> a usable view was obtained.
Rules: only update with clear visual evidence; attribute contents only to the fixture they are visibly inside; one short reasoning per update; do not hallucinate properties or contents.
Return STRICT JSON ONLY:
{"task_success": true, "failure_reason": null, "property_updates": [{"object_id": "...", "property": "...", "old_value": "...", "new_value": ..., "confidence": 0.0, "reasoning": "...", "is_opened": null}], "new_properties": [{"object_id": "...", "name": "...", "value": ..., "reasoning": "..."}], "contents_updates": [{"fixture_id": "...", "contents": [{"name": "...", "description": "..."}], "is_empty": false, "reasoning": "..."}], "peak_frame_column": null, "keyframe_labels": ["..."], "confidence": 0.0}
""")


def build_prompt(graph: MemoryGraph, manifest, action: str, target_id: str, rows: List[str], force_n: Optional[float]) -> str:
    belief = {"id": target_id, "facts": [graph.fact_text(f) for f in graph.facts_of(target_id, t=float("inf"))][:30]} if target_id in graph.entities else {"id": target_id, "note": "unknown"}
    nearby = [f"{e.id} ({e.label}) contents={(graph.current(e.id, 'contents').obj if graph.current(e.id, 'contents') else 'unknown')}"
              for e in graph.entities.values() if e.type in ("fixture", "door") and e.id != target_id][:15]
    caps = {k: getattr(manifest, k) for k in ("arms", "end_effector", "payload_kg", "gripper_max_open_m", "reach_m", "max_push_force_n", "max_pull_force_n")}
    return ANALYZER_PROMPT.substitute(robot=manifest.robot, robot_desc=manifest.description, capabilities=json.dumps(caps), belief=json.dumps(belief),
                                      action=action, target=target_id, force=("unknown" if force_n is None else f"{force_n:.0f} N"),
                                      rows=", ".join(rows), nearby="\n".join(nearby) or "(none)")


def capability_context(manifest, action: str, force_n: Optional[float]) -> Dict[str, Any]:
    ctx = {"robot": manifest.robot, "payload_kg": manifest.payload_kg, "gripper_max_open_m": manifest.gripper_max_open_m, "reach_m": manifest.reach_m,
           "max_push_force_n": manifest.max_push_force_n, "max_pull_force_n": manifest.max_pull_force_n, "action": action}
    if force_n is not None:
        ctx["applied_force_n"] = force_n
    return ctx


def apply_analysis(graph: MemoryGraph, result: Dict[str, Any], manifest, action: str, target_id: str, t: float,
                   force_n: Optional[float] = None, evidence: Optional[List[str]] = None, source: str = "interaction") -> Dict[str, Any]:
    """Write MessyMem-schema analyzer output into the robot's LOCAL memory graph as scoped, timestamped facts.
    source: 'interaction' for a real/measured body; the caller passes 'privileged_sim' when the outcome comes from a
    privileged simulator backend (its outcomes are simulator state, not measurements)."""
    evidence = list(evidence or []); ctx = capability_context(manifest, action, force_n); robot = manifest.robot
    reason = result.get("failure_reason")
    for u in result.get("property_updates", []) or []:
        oid = u.get("object_id") or target_id
        if oid not in graph.entities:
            continue
        name, val, conf = u.get("property"), u.get("new_value"), float(u.get("confidence", 0.7))
        if name == "openable" and val is False and reason == "no_motion_despite_contact":
            graph.assert_fact(oid, "open_attempt", "no_motion_despite_contact", t, observer=robot, confidence=conf, source=source,
                              scope="body", body=robot, capability_context=ctx, evidence=evidence)   # 'locked' only via canvas promotion
            continue
        sc = scope_of(name)
        graph.assert_fact(oid, name, val, t, observer=robot, confidence=conf, source=source, scope=sc, body=robot if sc == "body" else None,
                          capability_context=ctx, evidence=evidence)
        if name == "openable" and u.get("is_opened") is not None:
            graph.assert_fact(oid, "is_opened", bool(u["is_opened"]), t, observer=robot, confidence=conf, source=source, evidence=evidence)
    for p in result.get("new_properties", []) or []:
        oid = p.get("object_id") or target_id
        if oid in graph.entities and p.get("name"):
            sc = scope_of(p["name"])
            graph.assert_fact(oid, p["name"], p.get("value"), t, observer=robot, source=source, scope=sc, body=robot if sc == "body" else None,
                              capability_context=ctx, evidence=evidence)
    for c in result.get("contents_updates", []) or []:
        fid = c.get("fixture_id")
        if fid in graph.entities:
            names = [x.get("name") for x in (c.get("contents") or []) if x.get("name")]
            graph.assert_fact(fid, "contents", ", ".join(names) if names else "empty", t, observer=robot, source=source, evidence=evidence)
    ok = bool(result.get("task_success"))
    return {"action": action, "target": target_id, "success": ok, "failure_reason": reason, "t": t, "evidence": evidence}
