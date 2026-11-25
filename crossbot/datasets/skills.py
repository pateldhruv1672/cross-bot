"""Skill-first xArm-cell dataset: taxonomy, offline verifiers, grouped splits and inventory classification.

Dhruv 2026-11-12 11:21 PT: record short independently verified skills and train ONE instruction-conditioned multitask
xArm-cell policy; robot agents compose, verify and retry. Full coffee-workflow completion is not a prerequisite for an
independently ready skill. Verifiers below read recorded simulator state (privileged) to LABEL episodes; those values are
never policy inputs.
"""
from __future__ import annotations
import hashlib, json
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

FINAL_STATION_SETUP_SHA = "994cb032e4c21614"     # setup.json of merged #60 (main), LF line endings
BUTTONS = ["power", "one_cup", "two_cups", "hot_water_steam", "rinse", "ground_coffee"]
FILL_CODES = {"empty": 0, "half": 1, "half_full": 1, "full": 2}


@dataclass(frozen=True)
class Skill:
    id: int
    name: str
    arms: str                      # "one" (either arm, identity recorded) or "both" (synchronized bimanual)
    params: Tuple[str, ...]
    instruction: str               # template; filled only from explicit episode metadata (goal fields), never names
    pre: str
    post: str
    verifier: str
    learned: bool = True


SKILLS: Dict[str, Skill] = {s.name: s for s in [
    Skill(0, "press_button", "one", ("button",), "press the {button} button",
          "machine reachable; target button released; required machine state (e.g. power on for brew buttons)",
          "target travel >= 3.5 mm then released (< 0.5 mm); every other button < 0.5 mm; machine state change == goal.expect; idle arm and objects undisturbed",
          "verify_press"),
    Skill(1, "pick_cup", "one", ("fill",), "pick up the {fill} cup",
          "cup upright, free on the table/handover spot, gripper empty",
          "cup lifted >= 20 mm off its support, tilt < 10 deg, held for >= 1 s, fill unchanged (no spill proxy breach)", "verify_pick"),
    Skill(2, "place_cup_under_outlet", "one", ("fill",), "place the cup under the coffee outlet",
          "cup held upright; drip tray free", "cup on drip tray within 5 mm of the measured outlet target, upright < 5 deg, released, gripper clear of the wand",
          "verify_place_outlet"),
    Skill(3, "remove_cup_from_machine", "one", ("fill",), "take the cup out from under the outlet",
          "cup on drip tray; brew finished (environment state)", "cup held clear of the machine body, upright, fill unchanged", "verify_remove"),
    Skill(4, "place_cup_on_handover_table", "one", ("fill",), "put the cup on the handover spot",
          "cup held upright", "cup inside the handover spot radius, upright, released, stable 1 s", "verify_place_spot"),
    Skill(5, "stabilize_cup_and_seat_lid", "both", ("fill",), "hold the cup and put the lid on",
          "open cup (any fill) on the spot; lid staged off the fill path; both arms free",
          "lid seated: lid vs cup z <= 1 mm, xy <= 1.5 mm, tilt <= 3 deg right after release AND after 1.5 s with grippers away; cup never tipped",
          "verify_lid_seated"),
    Skill(6, "place_lidded_cup_in_tray", "one", ("fill",), "put the covered cup on the tray",
          "lidded cup on the spot", "cup in a tray slot, upright, lid still seated", "verify_tray"),
    Skill(7, "wait_for_brew", "none", (), "", "brew started", "machine.brewing cleared", "environment", learned=False),
]}
SKILL_IDS = {s.name: s.id for s in SKILLS.values()}


def _rows_arr(rows, f):
    return np.array([f(r) for r in rows], float)


def verify_press(ep: Dict[str, Any], start: int = 0, end: Optional[int] = None) -> Dict[str, Any]:
    """Offline verifier for press_button on a recorded (segment of an) episode. Uses the goal recorded in meta
    (explicit metadata), button travel, machine state, both arms' joints and the object pose from the steps."""
    meta = ep["meta"]; rows = ep["rows"][start:end]
    goal = (meta.get("scene") or {}).get("goal") or {}
    res = {"skill": "press_button", "ok": False, "checks": {}, "goal_button": goal.get("button"), "arm": goal.get("arm")}
    if goal.get("type") != "press" or goal.get("button") not in BUTTONS:
        res["error"] = "meta.scene.goal is not an explicit press goal"; return res
    if not rows or "buttons" not in rows[0] or "machine" not in rows[0]:
        res["error"] = "steps lack buttons/machine state"; return res
    b = goal["button"]; arm = goal.get("arm")
    tr = {k: _rows_arr(rows, lambda r, k=k: r["buttons"].get(k, np.nan)) for k in rows[0]["buttons"]}
    c = res["checks"]
    c["target_max_travel_mm"] = round(float(np.nanmax(tr[b])) * 1000, 2)
    c["target_final_travel_mm"] = round(float(tr[b][-1]) * 1000, 2)
    c["other_max_travel_mm"] = round(max([float(np.nanmax(v)) for k, v in tr.items() if k != b] or [0.0]) * 1000, 2)
    exp = goal.get("expect") or {}
    last = rows[-1]["machine"]
    c["machine_expect"] = exp; c["machine_final"] = {k: last.get(k) for k in exp}
    c["machine_ok"] = all(last.get(k) == v for k, v in exp.items()) and bool(exp)
    pre = goal.get("machine_state") or {}
    c["precondition_ok"] = all(rows[0]["machine"].get(k) == v for k, v in pre.items())
    other = "right" if arm == "left" else "left"
    if arm in ("left", "right"):
        q = np.array([r["arms"][other]["q"] for r in rows], float)
        c["idle_arm"] = other; c["idle_arm_max_joint_motion_rad"] = round(float(np.ptp(q, 0).max()), 4)
    if rows[0].get("object_pose"):
        p = np.array([r["object_pose"]["pos"] for r in rows], float)
        c["object_max_disp_mm"] = round(float(np.linalg.norm(p - p[0], axis=1).max()) * 1000, 2)
    act = sum(1 for r in rows if isinstance(r.get("action"), dict) and all(isinstance(r["action"].get(a), dict) for a in ("left", "right")))
    if arm in ("left", "right") and act == len(rows) and len(rows) > 1:
        qa = np.array([r["action"][arm]["q"] for r in rows[:-1]], float); qn = np.array([r["arms"][arm]["q"] for r in rows[1:]], float)
        c["acting_arm_tracking_max_rad"] = round(float(np.abs(qa - qn).max()), 4)          # target(t) vs measured(t+1)
        c["acting_arm_tracking_p95_rad"] = round(float(np.percentile(np.abs(qa - qn).max(1), 95)), 4)
    c["action_rows"] = f"{act}/{len(rows)}"
    res["ok"] = bool(c["target_max_travel_mm"] >= 3.5 and c["target_final_travel_mm"] < 0.5 and c["other_max_travel_mm"] < 0.5
                     and c["machine_ok"] and c["precondition_ok"] and c.get("idle_arm_max_joint_motion_rad", 0) < 0.01
                     and c.get("object_max_disp_mm", 0) < 2.0 and act == len(rows))
    return res


VERIFIERS = {"press_button": verify_press}


def setup_sha_lf(station: Optional[Dict[str, Any]], setup_bytes: Optional[bytes] = None) -> Optional[str]:
    """Recorded setup_sha256 is computed on raw bytes, so a CRLF checkout (Windows laptop) of the identical setup.json
    hashes differently (coffee-flow 5e38f19a == main 994cb032 after LF normalisation). Prefer hashing LF bytes."""
    if setup_bytes is not None:
        return hashlib.sha256(setup_bytes.replace(b"\r\n", b"\n")).hexdigest()[:16]
    return (station or {}).get("setup_sha256")


# ------------------------------------------------------------------------------------------- grouped splits
def split_group(meta: Dict[str, Any]) -> str:
    """Group key shared by every clip cut from the same scene: the scene seed (siblings re-recorded with the same seed
    on another code version stay in the same group); falls back to the source episode name."""
    s = meta.get("seed")
    return f"seed:{s}" if s is not None else f"episode:{meta.get('episode')}"


def assign_split(group: str, heldout_fraction: float = 0.2, salt: str = "crossbot-skill-v1") -> str:
    h = int(hashlib.sha256(f"{salt}:{group}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "heldout" if h < heldout_fraction else "train"


# ------------------------------------------------------------------------------------------- inventory classes
HELD_PHASES = {"close", "lift", "carry", "insert", "hold", "lower", "descend", "slide_in", "slide_out"}


def classify(rec: Dict[str, Any], verifier: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """usable_for_training (a candidate still needing listed sign-offs) | diagnostic_only | failure_library | unusable."""
    reasons, blockers = [], []
    man = rec.get("manifest") or {}
    if rec.get("robot") and rec.get("robot") != "xarm7_bimanual":
        return {"class": "other_embodiment", "reasons": [f"robot {rec.get('robot')}: not the xArm cell (separate dataset and model)"]}
    if rec.get("schema") != "crossbot-episode/v1" or not rec.get("steps") or not rec.get("frames_files"):
        return {"class": "unusable", "reasons": ["not crossbot-episode/v1 or no frames/steps"]}
    if rec.get("hash_ok") is False or rec.get("manifest") is None:
        return {"class": "unusable", "reasons": ["manifest missing or hash mismatch"]}
    if rec.get("action_rows_complete", 0) < rec.get("steps", 0):
        return {"class": "unusable", "reasons": ["actions missing on some steps"]}
    station = json.loads(rec["station"]) if isinstance(rec.get("station"), str) else rec.get("station")
    final = rec.get("setup_sha_lf") == FINAL_STATION_SETUP_SHA
    phases = set(rec.get("phases") or [])
    held = bool(phases & HELD_PHASES) or rec.get("task") in ("cup_place",) or any(p.startswith("lid_") for p in phases)
    if rec.get("evaluation_only") or "validation" in str(rec.get("run", "")) or "outlet" in str(rec.get("run", "")):
        return {"class": "diagnostic_only", "reasons": ["evaluation-only perception capture (viewpoint bursts, not a skill demonstration)"]}
    if not final:
        reasons.append(f"not the final merged station (setup {rec.get('setup_sha_lf')})")
    if held:
        reasons.append("held-object planning recorded before the reviewed held-object/attach/finger-contact fixes "
                       "(coffee 8b3ec64/1e7f80b, not yet run in simulation): not a collision-validated demonstration")
    if man.get("success") is not True:
        return {"class": "failure_library" if not reasons or held else "diagnostic_only",
                "reasons": reasons + [f"outcome {man.get('outcome')}: {man.get('failure_mode')}"]}
    if verifier is not None and not verifier.get("ok"):
        reasons.append("offline verifier failed")
    if reasons:
        return {"class": "diagnostic_only", "reasons": reasons}
    if rec.get("excluded_from_training"):
        blockers.append(f"excluded_from_training set by recorder ({rec.get('purpose')}); needs owner/coordinator release")
    if rec.get("target_source") is None:
        blockers.append("target_source missing")
    if not rec.get("version_fields"):
        blockers.append("no code commit in meta (source version only by time window)")
    for e in rec.get("gate_errors") or []:
        if "stale render" in e:
            blockers.append("stale first render: trim leading frames (segment boundary) before use")
    return {"class": "usable_for_training", "reasons": [], "blockers": blockers}



# ------------------------------------------------------------------------------------------- acting arm in the instruction
ARMS = ("left", "right")


def arm_instruction(text: str, arm: Optional[str]) -> str:
    """Name the acting arm in the task text (one-arm skills): ``"press the power button" -> "press the power button
    with the left arm"``. Only from explicit metadata (goal.arm); an unknown arm leaves the text unchanged."""
    text = (text or "").strip()
    if arm not in ARMS or not text:
        return text
    if instruction_arm(text) is not None:
        return text
    return f"{text} with the {arm} arm"


def instruction_arm(text: Optional[str]) -> Optional[str]:
    """The arm a task text names (``"... with the left arm"``), ``"both"`` if it names both, else None."""
    t = (text or "").lower()
    named = [a for a in ARMS if f"{a} arm" in t]
    return None if not named else (named[0] if len(named) == 1 else "both")


# ------------------------------------------------------------------------------------------- one split policy
SPLITS_PATH = Path(__file__).resolve().parents[2] / "configs" / "datasets" / "splits_v1.json"
_SPLITS: Optional[Dict[str, Any]] = None


def split_policy() -> Dict[str, Any]:
    global _SPLITS
    if _SPLITS is None:
        _SPLITS = json.loads(SPLITS_PATH.read_text())
    return _SPLITS


def normalize_split(s: Optional[str]) -> Optional[str]:
    """train | heldout | None; legacy aliases (val, test, held_out, eval) -> heldout."""
    if s is None:
        return None
    s = str(s).lower()
    return s if s in ("train", "heldout") else split_policy()["legacy_aliases"].get(s, s)


def layout_split(layout_id: Optional[str]) -> Optional[str]:
    if not layout_id:
        return None
    return "heldout" if layout_id in set(split_policy()["heldout_layouts"]) else "train"


def layout_of(meta: Dict[str, Any]) -> Optional[str]:
    mt = meta.get("multitable")
    return mt.get("layout_id") if isinstance(mt, dict) else None


def canonical_split(meta: Dict[str, Any]) -> Dict[str, Any]:
    """The split of one recorded episode under the single policy, reconciled with what the recorder wrote.
    Returns {split: train|heldout|None, policy, group, conflict: str|None, recorded, recorded_policy}."""
    pol = split_policy(); layout = layout_of(meta)
    out = {"policy": pol["policy"], "group": f"layout:{layout}" if layout else None, "split": layout_split(layout),
           "recorded": meta.get("split"), "recorded_policy": meta.get("split_policy"), "conflict": None}
    rec = normalize_split(meta.get("split"))
    if out["split"] is None:
        out["conflict"] = "no machine layout in meta: the layout-grouped policy cannot assign a split"
        return out
    if meta.get("split_policy") == pol["policy"]:
        if rec != out["split"]:
            out["conflict"] = f"recorded split {meta.get('split')!r} != policy split {out['split']!r} under the same policy"
    elif rec == "heldout" and out["split"] == "train":
        out["conflict"] = (f"legacy job split {meta.get('split')!r} (held-out colours/families possible) on train layout "
                           f"{layout}: excluded, never relabelled into train")
    return out
