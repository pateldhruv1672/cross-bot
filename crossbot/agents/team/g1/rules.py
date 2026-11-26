"""G1 hard limits and world rules the Safety agent enforces. The planner model never overrides these.

Every number has a source: the G1 resume (configs/robots/resumes/g1.yaml), the env pack, or a stated engineering margin.
Limits that need live sensing (tilt, grip) are checked from executor telemetry; on a backend without that telemetry the
check is reported as UNMEASURED, never as passed."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass(frozen=True)
class G1Limits:
    human_stop_distance_m: float           # resume.safety.human_stop_distance_m
    max_base_speed_mps: float              # resume.safety.max_base_speed_mps
    bimanual_payload_kg: float             # resume.manipulation.bimanual_payload_kg
    tray_tilt_max_deg: float = 8.0         # cup spill proxy: full D00864 cup brims at ~15.8 deg (cross-bot/state/cupAsset/spillProxy); ~2x margin
    tray_tilt_stop_deg: float = 12.0       # stop the carry above this (still below the 15.8 deg brim proxy)
    min_hands_on_tray: int = 2             # tray attrs.min_grippers in the env pack (read at run time when present)
    arrival_tolerance_m: float = 0.5       # navigation arrival check against the destination approach pose
    arrival_yaw_tolerance_deg: float = 15.0  # heading check at an approach pose that has a yaw (pack map)
    route_door_margin_m: float = 1.2       # a door within this distance of the straight route is "on the route"
    lease_margin_s: float = 20.0           # stop waiting this long before the claim lease ends

    @classmethod
    def from_resume(cls, resume) -> "G1Limits":
        s, m = resume.safety, resume.manipulation
        return cls(human_stop_distance_m=float(s.human_stop_distance_m), max_base_speed_mps=float(s.max_base_speed_mps),
                   bimanual_payload_kg=float(m.bimanual_payload_kg))


MOBILITY_SKILLS = ("navigate_to", "carry", "open_door")          # handled by the Navigation agent
OBSERVATION_SKILLS = ("survey", "inspect")                        # allowed before accepting a task (no contact, no carrying)
MANIPULATION_SKILLS = ("pick", "place", "press", "handover", "carry", "move_arm_to", "open_door")


def live_skills() -> Optional[Tuple[str, ...]]:
    """Skills the G1 body can execute in this run. None = every catalog skill on this body (symbolic world, labelled history).
    Set CROSSBOT_G1_LIVE_SKILLS (comma list) when the G1 is routed to a live Isaac executor; the list must match the
    executor's ready.json "skills" (agreed contract: navigate_to, pick, carry, place). Observation skills are NOT live on the
    G1: fresh customer observations come from the Go2 through shared memory / the locate_person handover."""
    v = os.environ.get("CROSSBOT_G1_LIVE_SKILLS")
    return tuple(s.strip() for s in v.split(",") if s.strip()) if v else None


def demo_table() -> Optional[str]:
    """One-coffee cafe demo (cross-bot/state/parallelRun/xarmCompletion/oneCoffeeDemo): the customer table is a CONFIGURED demo
    fixture (CROSSBOT_G1_DEMO_TABLE, e.g. table_a), not a customer observation. No Go2 dependency and no dynamic customer
    lookup in this milestone: the destination is this table, freshness of the guest's location is not required, and every
    use is reported as fallback DEMO-TABLE. Unset = the normal thesis behaviour (destination from fresh memory)."""
    v = os.environ.get("CROSSBOT_G1_DEMO_TABLE")
    return v.strip() if v and v.strip() else None


def start_pose_file() -> Optional[str]:
    """Executor ready.json whose measured robot_pose_lab is the G1's start pose before its first skill result (strict live
    runs make no symbolic observation)."""
    v = os.environ.get("CROSSBOT_G1_READY")
    return v.strip() if v and v.strip() else None


def on_stale_kinds(kind_spec) -> list:
    """Kinds the env pack declares for refreshing a stale precondition of this task kind (on_stale entries are objects)."""
    out = []
    for o in (getattr(kind_spec, "on_stale", None) or []):
        k = getattr(o, "kind", None) if not isinstance(o, (str, dict)) else (o if isinstance(o, str) else o.get("kind"))
        if k:
            out.append(k)
    return out
