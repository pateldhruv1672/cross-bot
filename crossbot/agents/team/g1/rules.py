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
    top_view_max_age_s: float = 5.0        # g1_top_cam view older than this is stale (executor republishes ready.json ~1 Hz; a G1 at
                                           # 0.5 m/s moves 2.5 m in 5 s, more than one advance step): engineering margin, ledger G1-T7
    latest_max_age_s: float = 0.5          # latest geometry frame (top_view.json): the producer's own bound (OBS_MAX_AGE_S)
    perceived_max_age_s: float = 3.0       # perceived frame (top_view_perceived.json) when cited: SAM 3 latency + margin; unmeasured
                                           # in Isaac (skill layer: the bound is the team's decision), ledger G1-T7
    cited_max_age_s: float = 180.0         # the CITED frame as decision context (Qwen + Cosmos): older -> step refused and returned.
                                           # Sized to measured planner latency (OpenRouter Qwen 39-152 s per call, 2026-11-28; coordinator
                                           # 03:30); labelled. Motion additionally needs a LIVE 0.5 s frame and no change (Safety S19)
    change_range_tol_m: float = 0.05       # S19: a sector range / person distance must not shrink by more than this (noise margin, G1-T7)
    change_pose_tol_m: float = 0.05        # S19: robot moved since the cited frame (G1-T7)
    change_yaw_tol_deg: float = 2.0        # S19: robot turned since the cited frame (G1-T7)
    coverage_wait_s: float = 3.0           # how long Safety waits for the executor's coverage answer (unknown after that)
    min_seen_fraction: float = 1.0         # E8 (coordinator 05:30): everything a step enters must have been observed (the executor's
                                           # zero-unseen rule); applies to published sector/side seen fractions; coverage_req answers are
                                           # checked as unseen == 0. Unknown counts as unseen (fail-closed). The 0.95 margin is removed.

    @classmethod
    def from_resume(cls, resume) -> "G1Limits":
        s, m = resume.safety, resume.manipulation
        return cls(human_stop_distance_m=float(s.human_stop_distance_m), max_base_speed_mps=float(s.max_base_speed_mps),
                   bimanual_payload_kg=float(m.bimanual_payload_kg))


MOBILITY_SKILLS = ("navigate_to", "carry", "open_door", "approach")   # handled by the Navigation agent (advance goes to the skill layer as is)
OBSERVATION_SKILLS = ("survey", "inspect", "look_around")         # allowed before accepting a task (no contact, no carrying)
PERCEPTION_WALKS = ("advance", "approach")                        # walks admitted on the live top view (fresh view, sigma + clearance gates)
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


def authored_approach_baseline() -> bool:
    """LABELLED BASELINE (CROSSBOT_G1_AUTHORED_APPROACH=1): walks to a table may end at the env pack's authored approach pose
    (navigate_to / carry to the table), as before the top camera. Off in team mode: the delivery stance comes from the
    planner's approach(table, side) against the table the robot perceives. Never deleted; every use is fallback G1-T9."""
    return os.environ.get("CROSSBOT_G1_AUTHORED_APPROACH") == "1"


# Decisions still made by CODE for the G1 (not by the planner), fallback-ledger style. Journalled once at team build
# ("code_decisions") and, each time one is used, as a fallback with its id so the run result lists it. Target: zero.
CODE_DECISIONS = [
    {"id": "G1-T1", "where": "g1_navigation.plan_route (navigate_to, approach, carry)",
     "what": "path geometry: A* on the env pack's authored occupancy grid between the planner's destination and the own pose",
     "why": "no perceived local map yet; the planner picks where to go, code picks the path (like cuRobo inside an arm skill)",
     "target": "path from a short-term local map built from g1_top_cam + MID-360 views"},
    {"id": "G1-T2", "where": "g1_navigation navigate_to(tray)",
     "what": "pickup stance = the executor's authored tray approach pose", "why": "the executor's pick admission requires that pose",
     "target": "approach(pickup surface, side) on the perceived counter once the executor accepts a perceived pickup stance"},
    {"id": "G1-T3", "where": "topview.stance (approach)",
     "what": "stance = perceived edge midpoint + executor place_standoff_m along the perceived outward normal, facing the table",
     "why": "geometry from the planner's (table, side) and the measured edge; no choice", "target": "kept (geometry), listed for completeness"},
    {"id": "G1-T4", "where": "g1_navigation.route start",
     "what": "route start = own last body report, else ready.json robot_pose_lab (executor pelvis pose, its G1-S3)",
     "why": "no fused localisation published by the G1 yet", "target": "pose_estimate from MID-360 + top camera localisation"},
    {"id": "G1-T5", "where": "g1_navigation.move", "what": "a door memory says is closed on the route is opened first (navigate_to + open_door)",
     "why": "legacy door handling inside the walk", "target": "the planner chooses open_door from the view (not live on the G1; unused in the cafe)"},
    {"id": "G1-T6", "where": "G1Planner (claim keep-alive, refresh mode, loop guard, completion withheld)",
     "what": "lease renewal, entering the refreshing phase on a stale precondition, the no-progress stop, withholding completion "
             "until the Tray verifier passed", "why": "process bookkeeping and verification; the step itself is always Qwen's",
     "target": "kept as bookkeeping/verification"},
    {"id": "G1-T7", "where": "rules.G1Limits", "what": "latest frame 0.5 s (producer), perceived frame 3 s, cited frame 180 s (decision context), change tolerances 0.05 m / 2 deg, coverage wait 3 s, zero unseen (min seen fraction 1.0, E8)",
     "why": "engineering margins until measured on the sensor", "target": "values from the stationary capture (g1TopCamera coordinatorNotes.geometry)"},
    {"id": "G1-T8", "where": "G1Planner.demo_intake", "what": "configured demo table (CROSSBOT_G1_DEMO_TABLE)",
     "why": "one-coffee demo only", "target": "unset in team runs (run_cafe clears it)"},
    {"id": "G1-T9", "where": "g1_navigation / safety S12", "what": "authored table approach pose (CROSSBOT_G1_AUTHORED_APPROACH=1)",
     "why": "labelled baseline", "target": "never in team mode"},
]
