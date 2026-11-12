"""Visual evidence selection (MessyMem Sec. 3.4, App. B.3), after GraphRAG.

GraphRAG returns facts; each fact carries the keyframes it was derived from (evidence ids). Those keyframes, plus
keyframes linked to the retrieved entities and recent interaction frames, form the candidate pool. MessyMem's two
stages then pick a few frames: a text pass over a metadata catalog, then an image pass over thumbnails. The planner
gets the retrieved facts AND these frames (fine visual detail a fact cannot hold: a name on a cup, clutter)."""
from __future__ import annotations
from string import Template
from typing import Any, Dict, List
from .graph import MemoryGraph
from .keyframes import KeyframeBank

STAGE1 = Template(r"""You are a keyframe retrieval agent for the planner of robot "$robot".
The robot has been given this task: "$goal"
Relevant memory facts (from graph retrieval):
$facts
Below is a catalog of stored keyframes. Each row: idx | frame_id | trigger | robot | camera | action | depicted entities | labels
$catalog
Choose up to $max_k keyframes that would most help the planner (objects/people/places in the task, container interiors, spatial relationships, door states). Return [] if none help.
Return STRICT JSON ONLY: {"chosen": [{"idx": <i>, "frame_id": "<first 12 chars>", "reason": "<one line>"}]}
""")
STAGE2 = Template(r"""You are selecting visual evidence for the planner of robot "$robot". Task: "$goal".
You see $n thumbnails, in this order: $order. Select at most $max_k clear, non-redundant frames that help. Drop blurry or duplicate views.
Return STRICT JSON ONLY: {"chosen": [{"frame_id": "<first 12 chars>", "reason": "<one line>"}]}
""")


def candidate_pool(graph: MemoryGraph, fact_ids: List[str], bank: KeyframeBank, cap_evidence=24, cap_entities=12, cap_recent=6):
    ev = [k for f in fact_ids for k in graph.facts[f].evidence if k in bank.frames]
    ents = {graph.facts[f].subject for f in fact_ids} | {graph.facts[f].obj for f in fact_ids if isinstance(graph.facts[f].obj, str)}
    pool, seen = [], set()
    for ks in (ev[:cap_evidence], [k.frame_id for k in bank.linked_to(ents)][:cap_entities], [k.frame_id for k in bank.recent_interactions(cap_recent)]):
        for fid in ks:
            if fid not in seen:
                seen.add(fid); pool.append(bank.frames[fid])
    return pool


def select_frames(goal: str, robot: str, graph: MemoryGraph, fact_ids: List[str], bank: KeyframeBank, vlm, max_k1=8, max_k2=4) -> List[Dict[str, Any]]:
    pool = candidate_pool(graph, fact_ids, bank)
    if not pool:
        return []
    rows = [f"{i} | {k.frame_id[:12]} | {k.trigger} | {k.robot} | {k.camera} | {k.action or '-'} | {','.join(k.scene_graph_nodes)} | "
            + ",".join(l.get("label", "") for l in k.labels) for i, k in enumerate(pool)]
    facts = "\n".join("- " + graph.fact_text(graph.facts[f]) for f in fact_ids[:15])
    s1 = vlm.json(STAGE1.substitute(robot=robot, goal=goal, facts=facts, catalog="\n".join(rows), max_k=max_k1), kind="retrieve_text")
    short = [pool[c["idx"]] for c in s1.get("chosen", []) if isinstance(c.get("idx"), int) and 0 <= c["idx"] < len(pool)]
    if not short:
        return []
    s2 = vlm.json(STAGE2.substitute(robot=robot, goal=goal, n=len(short), order=", ".join(k.frame_id[:12] for k in short), max_k=max_k2),
                  images=[k.thumb_path or k.image_path for k in short if (k.thumb_path or k.image_path)], kind="retrieve_image")
    by = {k.frame_id[:12]: k for k in short}
    return [{"frame_id": by[c["frame_id"]].frame_id, "image_path": by[c["frame_id"]].image_path, "robot": by[c["frame_id"]].robot,
             "trigger": by[c["frame_id"]].trigger, "camera": by[c["frame_id"]].camera, "reason": c.get("reason", "")}
            for c in s2.get("chosen", []) if c.get("frame_id") in by]
