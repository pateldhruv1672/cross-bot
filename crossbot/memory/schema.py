"""Shared memory vocabulary. Keyframe metadata follows MessyMem App. B.2; world vs body scoping is our extension."""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional

WORLD = "world"   # true regardless of who observes it (position, contents, door state, locked once proven)
BODY = "body"     # true for one body under stated capabilities (pickable, pushable, accessible, affordance)

BODY_CONDITIONED = {"accessible", "pickable", "pushable", "reachable", "mobility", "interaction", "open_attempt", "traversable"}
WORLD_FACTS = {"fullness", "is_opened", "locked", "openable", "material", "has_handle", "door_state", "open_force_n", "occupied_by",
               "state", "contents", "located_in", "on", "inside", "held_by", "sitting_at"}


def scope_of(name: str) -> str:
    """Unknown open-vocabulary properties default to body-conditioned: safer to under-share than to publish a
    body-dependent outcome as a world fact (MessyMem's single-robot assumption, unsafe with several bodies)."""
    return WORLD if name in WORLD_FACTS else BODY


@dataclass
class Keyframe:
    frame_id: str
    timestamp: float
    robot: str
    camera: str
    trigger: str                         # interaction_pre | interaction_during | interaction_post | interaction_peak | scene_graph_delta
    session_id: str = ""
    action: Optional[str] = None
    parent_frame: Optional[str] = None
    scene_graph_nodes: List[str] = field(default_factory=list)
    robot_pose: Optional[List[float]] = None
    tags: List[str] = field(default_factory=list)
    labels: List[Dict[str, str]] = field(default_factory=list)
    caption: str = ""
    image_path: str = ""
    thumb_path: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

INTERACTION_TRIGGERS = ("interaction_pre", "interaction_during", "interaction_post", "interaction_peak")
