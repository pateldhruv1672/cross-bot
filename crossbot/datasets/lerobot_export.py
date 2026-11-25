"""crossbot-episode/v1 -> LeRobot dataset v3.0 (LeRobot >= 0.7.0, CODEBASE_VERSION "v3.0").

One recording, two exports:
  variant="rgb"  : RGB video per camera + state/action/camera geometry/labels (no depth).
  variant="rgbd" : the same, plus raw depth (depth optical frame) and colour-aligned depth per camera, stored
                   losslessly as uint16 millimetre images (LeRobot raw-depth images, ``info.is_depth_map``,
                   ``info.depth_unit = "mm"``). LeRobot's depth *video* path quantizes to 12-bit log codes and is
                   therefore NOT used.

Key naming keeps LeRobot policy semantics intact: only ``observation.state`` and ``observation.images.*`` start with
``observation`` (``dataset_to_policy_features`` turns every other ``observation.*`` key into a STATE input and every
``action*`` key into an ACTION output). Geometry, timing, labels, privileged simulator truth and auxiliary signals use
the ``camera.``, ``time.``, ``label.``, ``privileged.``, ``aux.`` and ``command.`` prefixes so a policy never consumes
them by accident. ``privileged.*`` is simulator ground truth for evaluation only.

Timestamps follow LeRobot (``frame_index / fps``, fps = meta.record_hz). The recorded simulator time is kept in
``time.sim_s``; a step whose simulator interval differs from 1/fps sets ``time.gap_before = 1`` and fails the
dataset-content gate (it is allowed only in diagnostic exports).

The importable part needs only numpy; ``export()`` imports lerobot lazily.
"""
from __future__ import annotations
import hashlib, json, subprocess, time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
import numpy as np

CONVERTER_VERSION = "crossbot-lerobot-export/2"  # 2: press QA v1 gates (actions, frame numbering, arm in instruction, one split policy, applied lighting, contact log, trim labels)
SCHEMA = "crossbot-episode/v1"
DEPTH_SUFFIXES = (("depth_raw", "depth_mm"), ("depth_aligned", "aligned_mm"))
LABEL_NAMES = ["success", "scripted_expert", "held_out", "privileged_targets", "diagnostic", "excluded_from_training",
               "full_serving_success"]
# Per-frame task state (recorder contract, section "Task-state fields" in docs/DATASETS.md). Every field is read ONLY from
# an explicit per-step record; absent -> explicit unknown (-1 / NaN / "unknown"). Nothing is inferred from scene config,
# episode or file names, or the spawn fill variant.
LID_STATES = {"absent": 0, "staged": 1, "grasped": 2, "aligned": 3, "seated": 4, "released": 5, "verified_closed": 6, "failed": 7}
ARM_CODES = {"none": 0, "left": 1, "right": 2, "both": 3}
SERVING_TASKS = {"make_coffee", "serve_coffee"}
# Closure evidence that does NOT count as verified closure (dataPlan.lidWorkflow.requirements.verification).
NON_VERIFYING_CLOSURE = {"spawn_fit", "visibility", "teleport", "scripted_attachment", "rim_contact", "weld", "fixed_joint"}
TARGET_SOURCE_CODE = {"perception": 0, "privileged": 1}
HELD_OUT_SPLITS = {"val", "test", "heldout", "held_out", "eval"}
# D435i model in this repo (d435i_profile.json "rgb_to_depth_offset_m", alignment.py: X_colour = X_depth - tx):
# the depth optical origin sits at x = -tx in the colour optical frame, same orientation.
DEFAULT_RGB_TO_DEPTH_OFFSET_M = 0.015


# Training-input view "rgbd_input": RGB video + depth encoded for RGB image encoders ("depth3-v1"), built from the
# lossless colour-ALIGNED depth (pixel-aligned with the RGB image, intrinsics K_color). Fixed constants, never per-image
# normalisation: ch0 linear depth, ch1 inverse depth (near-range precision), ch2 validity. Invalid/no-return -> (0,0,0).
DEPTH3 = {"name": "depth3-v1", "source": "aligned_mm (colour optical frame)", "d_min_m": 0.15, "d_max_m": 2.5,
          "channels": ["linear (d-dmin)/(dmax-dmin)", "inverse (1/d-1/dmax)/(1/dmin-1/dmax)", "valid (dmin<=d<=dmax)"],
          "dtype": "uint8 (stored lossless PNG image; loader returns float32 0..1)"}


def depth3(aligned_mm: np.ndarray) -> np.ndarray:
    d = aligned_mm.astype(np.float32) / 1000.0
    lo, hi = DEPTH3["d_min_m"], DEPTH3["d_max_m"]
    valid = (d >= lo) & (d <= hi)
    lin = np.clip((d - lo) / (hi - lo), 0, 1)
    inv = np.clip((1.0 / np.maximum(d, 1e-6) - 1.0 / hi) / (1.0 / lo - 1.0 / hi), 0, 1)
    out = np.stack([lin, inv, valid.astype(np.float32)], -1)
    out[~valid] = 0
    return np.rint(out * 255).astype(np.uint8)

# ----------------------------------------------------------------------------------------------- reading
def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


REPR_META_FIELDS = ("scene", "machine_pose", "multitable")


def normalize_meta(meta: Dict[str, Any]) -> Dict[str, Any]:
    """Multitable recorders (datagen/multitable cec9976/97f98a0) store scene, machine_pose and multitable as Python
    repr strings instead of JSON objects. Parse them with ast.literal_eval (no code execution); record which fields
    were parsed; leave unparsable strings untouched."""
    import ast
    parsed = []
    for k in REPR_META_FIELDS:
        v = meta.get(k)
        if isinstance(v, str) and v[:1] in "{[":
            try:
                meta[k] = ast.literal_eval(v); parsed.append(k)
            except (ValueError, SyntaxError):
                pass
    if parsed:
        meta["_repr_fields_parsed"] = parsed
    return meta


def load_episode(path) -> Dict[str, Any]:
    d = Path(path)
    meta = json.loads((d / "meta.json").read_text())
    meta = normalize_meta(meta)
    rows = [json.loads(l) for l in (d / "steps.jsonl").read_text().splitlines() if l.strip()]
    man_p = d / "manifest.json"
    manifest = json.loads(man_p.read_text()) if man_p.exists() else None
    frames = sorted((d / "frames").glob("*.npz"))
    return {"dir": d, "meta": meta, "rows": rows, "manifest": manifest, "frames": frames}


def K3(k) -> np.ndarray:
    """Intrinsics as 3x3 from either {fx,fy,cx,cy} or a 3x3 nested list."""
    if isinstance(k, dict):
        return np.array([[k["fx"], 0, k["cx"]], [0, k["fy"], k["cy"]], [0, 0, 1]], float)
    a = np.asarray(k, float)
    if a.shape != (3, 3):
        raise ValueError(f"bad intrinsics {a.shape}")
    return a


def camera_size(cm: Dict[str, Any]) -> Tuple[int, int]:
    if "size" in cm:
        return int(cm["size"][0]), int(cm["size"][1])
    return int(cm["width"]), int(cm["height"])


def sim_time(row: Dict[str, Any]) -> Optional[float]:
    if "t_sim" in row:
        return float(row["t_sim"])
    ts = row.get("t_sensor") or {}
    if "sim_s" in ts:
        return float(ts["sim_s"])
    vals = [v for v in ts.values() if isinstance(v, (int, float))]
    return float(vals[0]) if vals else None


def T_color(entry) -> np.ndarray:
    T = entry.get("color") if isinstance(entry, dict) else entry
    return np.asarray(T, float).reshape(4, 4)


def T_color_depth(offset_m: float) -> np.ndarray:
    T = np.eye(4); T[0, 3] = -float(offset_m)
    return T


# ----------------------------------------------------------------------------------------------- robot profiles
def _vec(v, n) -> np.ndarray:
    if v is None:
        return np.full(n, np.nan, np.float32)
    a = np.asarray(v, np.float32).ravel()
    if a.size != n:
        raise ValueError(f"expected {n} values, got {a.size}")
    return a


class XArmBimanual:
    robot = "xarm7_bimanual"
    arms = ("left", "right")

    def __init__(self, meta):
        self.buttons = list(((meta.get("scene") or {}).get("machine") or {}).get("features", {}).get("buttons", {}).keys()) \
            or ["power", "one_cup", "two_cups", "hot_water_steam", "rinse", "ground_coffee"]

    def features(self):
        st = [n for a in self.arms for n in [f"{a}_joint{j + 1}" for j in range(7)] + [f"{a}_gripper"]]
        ee = [f"{a}_tcp_{c}" for a in self.arms for c in ("x", "y", "z", "qw", "qx", "qy", "qz")]
        return {
            "observation.state": {"dtype": "float32", "shape": (16,), "names": st},
            "action": {"dtype": "float32", "shape": (16,), "names": st},
            "aux.ee_pose_world": {"dtype": "float32", "shape": (14,), "names": ee},
            "privileged.object_pose": {"dtype": "float32", "shape": (7,), "names": ["x", "y", "z", "qw", "qx", "qy", "qz"]},
            "privileged.buttons": {"dtype": "float32", "shape": (len(self.buttons),), "names": self.buttons},
        }

    def values(self, row):
        st, act, ee = [], [], []
        for a in self.arms:
            s = row["arms"][a]
            st += list(_vec(s["q"], 7)) + [float(s["gripper"])]
            ac = (row.get("action") or {}).get(a)
            act += list(_vec(ac["q"], 7)) + [float(ac["gripper"])] if ac else [np.nan] * 8
            ee += list(_vec(s.get("tcp_pos"), 3)) + list(_vec(s.get("tcp_quat"), 4))
        op = row.get("object_pose")
        objp = np.r_[_vec(op["pos"], 3), _vec(op["quat"], 4)] if op else _vec(None, 7)
        btn = row.get("buttons") or {}
        return {"observation.state": np.asarray(st, np.float32), "action": np.asarray(act, np.float32),
                "aux.ee_pose_world": np.asarray(ee, np.float32), "privileged.object_pose": objp.astype(np.float32),
                "privileged.buttons": np.asarray([btn.get(b, np.nan) for b in self.buttons], np.float32)}

    privileged_note = "object_pose (Isaac get_world_poses, wxyz) and button travel are simulator ground truth"


class G1Revo2:
    robot = "g1_29dof_revo2"

    def __init__(self, meta):
        self.body = list(meta["body_joint_names"]); self.hand = list(meta["hand_joint_names"])
        if len(self.body) != 29 or len(self.hand) != 22:
            raise ValueError("G1 meta must list 29 body and 22 hand joints")
        self.n_cups = None

    def features(self):
        hc = [f"{s}_hand_cmd{k}" for s in ("left", "right") for k in range(6)]
        return {
            "observation.state": {"dtype": "float32", "shape": (51,), "names": self.body + self.hand},
            "action": {"dtype": "float32", "shape": (44,), "names": [f"{n}_target" for n in self.body] + hc + ["base_vx", "base_vy", "base_wz"]},
            "aux.body_qd": {"dtype": "float32", "shape": (29,), "names": self.body},
            "aux.joint_tau_measured": {"dtype": "float32", "shape": (29,), "names": self.body},
            "command.tau_ff": {"dtype": "float32", "shape": (29,), "names": self.body},
            "privileged.pelvis_pos": {"dtype": "float32", "shape": (3,), "names": ["x", "y", "z"]},
            "privileged.tray_pos": {"dtype": "float32", "shape": (3,), "names": ["x", "y", "z"]},
            "privileged.cups_pos": {"dtype": "float32", "shape": (12,), "names": [f"cup{i}_{c}" for i in range(4) for c in "xyz"]},
            "privileged.imu_sim": {"dtype": "float32", "shape": (10,), "names": ["qx", "qy", "qz", "qw", "wx_b", "wy_b", "wz_b", "vx_w", "vy_w", "vz_w"]},
        }

    def values(self, row):
        a = row.get("action") or {}
        hc = (a.get("hand_cmd") or {})
        act = np.r_[_vec(a.get("q_target"), 29), _vec(hc.get("left"), 6), _vec(hc.get("right"), 6), _vec(a.get("base_cmd"), 3)]
        cups = row.get("cups")
        cups_v = np.full(12, np.nan, np.float32)
        if cups:
            c = np.asarray(cups, np.float32).reshape(-1, 3)[:4]; cups_v[: c.size] = c.ravel()
        imu = row.get("imu_sim") or {}
        imu_v = np.r_[_vec(imu.get("quat_xyzw"), 4), _vec(imu.get("ang_vel_b"), 3), _vec(imu.get("lin_vel_w"), 3)] if imu else _vec(None, 10)
        return {"observation.state": np.r_[_vec(row["body_q"], 29), _vec(row["hand_q"], 22)].astype(np.float32),
                "action": act.astype(np.float32),
                "aux.body_qd": _vec(row.get("body_qd"), 29), "aux.joint_tau_measured": _vec(row.get("joint_tau_measured"), 29),
                "command.tau_ff": _vec(a.get("tau_ff"), 29),
                "privileged.pelvis_pos": _vec(row.get("pelvis"), 3), "privileged.tray_pos": _vec(row.get("tray"), 3),
                "privileged.cups_pos": cups_v, "privileged.imu_sim": imu_v.astype(np.float32)}

    privileged_note = "pelvis/tray/cup positions and the IMU stand-in are simulator root/body states (privileged)"


PROFILES = {"xarm7_bimanual": XArmBimanual, "g1_29dof_revo2": G1Revo2}


def profile_for(meta):
    r = meta.get("robot")
    if r not in PROFILES:
        raise ValueError(f"no LeRobot export profile for robot {r!r}")
    return PROFILES[r](meta)


# ----------------------------------------------------------------------------------------------- labels and gates
def episode_labels(ep: Dict[str, Any], diagnostic: bool) -> Dict[str, Any]:
    meta, man = ep["meta"], ep["manifest"] or {}
    split = meta.get("split")
    target_source = meta.get("target_source") or (meta.get("scene") or {}).get("target_source")
    excluded = bool(meta.get("excluded_from_training", False) or (meta.get("scene") or {}).get("excluded_from_training", False))
    success = man.get("success")
    lab = {
        "success": None if success is None else bool(success),
        "outcome": man.get("outcome"), "failure_mode": man.get("failure_mode"),
        "expert": meta.get("expert"), "scripted_expert": bool(meta.get("expert")),
        "target_source": target_source or "unknown",
        "split": split,
        "excluded_from_training": excluded, "diagnostic": bool(diagnostic),
    }
    code = lambda b: -1 if b is None else int(bool(b))
    if ep.get("verifier") is not None:          # skill item: recorded outcome and offline verifier
        v_ok = bool(ep["verifier"].get("ok"))
        lab["episode_manifest_success"] = lab["success"]; lab["segment_kind"] = segment_kind(ep)
        if lab["segment_kind"] == "skill_clip":
            # an explicitly declared sub-skill clip of a longer chain: the clip's own verifier decides
            lab["success_source"] = "segment verifier"; lab["success"] = v_ok
        else:
            # the whole recording or a TRIM of it (e.g. stale leading renders cut): trimming never turns a failed
            # recording into a success; both the manifest outcome and the verifier on the kept frames must pass
            lab["success_source"] = "manifest.success AND skill verifier"
            lab["success"] = None if lab["success"] is None else bool(lab["success"] and v_ok)
    sp = split_of_episode(ep)
    lab["split"] = sp["split"]; lab["held_out"] = None if sp["split"] is None else sp["split"] == "heldout"
    lab["split_policy"] = sp
    lab["full_serving_success"] = full_serving_success(meta, man)
    lab["vector"] = np.asarray([code(lab["success"]), code(lab["scripted_expert"]), code(lab["held_out"]),
                                TARGET_SOURCE_CODE.get(lab["target_source"], -1), code(lab["diagnostic"]),
                                code(lab["excluded_from_training"]), code(lab["full_serving_success"])], np.int64)
    return lab


def serving_required(meta) -> bool:
    """Explicit metadata only: meta.requires_lid, or meta.task naming the serving task (never the directory name)."""
    return bool(meta.get("requires_lid")) or meta.get("task") in SERVING_TASKS


def full_serving_success(meta, man) -> Optional[bool]:
    """True only if the manifest explicitly records task success AND a post-release lid verification by an accepted
    method (``manifest.serving = {lid_verified_after_release: true, verification: {method: ...}}``). Spawn fit,
    visibility, teleport/scripted attachment or rim contact never count. Missing evidence -> None (unknown); an explicit
    failure or non-verifying method -> False. Directory/episode names and scene configs are never consulted."""
    sv = (man or {}).get("serving")
    if not isinstance(sv, dict):
        return None if man is None or man.get("success") is not False else False
    if man.get("success") is False or sv.get("lid_verified_after_release") is False:
        return False
    method = str(((sv.get("verification") or {}).get("method")) or "").lower()
    if sv.get("lid_verified_after_release") is True and man.get("success") is True:
        return False if (not method or method in NON_VERIFYING_CLOSURE) else True
    return None


def instruction(meta) -> Optional[str]:
    return meta.get("instruction") or (meta.get("scene") or {}).get("instruction")


def segment_kind(ep: Dict[str, Any]) -> str:
    """whole | trim | skill_clip. Any cut is a TRIM unless the export item explicitly declares
    ``segment_kind: skill_clip`` (a sub-skill cut from a longer chain, judged by its own verifier)."""
    declared = ep.get("segment_kind")
    if declared in ("trim", "skill_clip", "whole"):
        return declared
    if ep.get("start", 0) == 0 and ep.get("end") in (None, ep.get("source_steps")):
        return "whole"
    return "trim"           # undeclared cuts are conservative: the recording's own outcome still has to be success


def split_of_episode(ep: Dict[str, Any]) -> Dict[str, Any]:
    """One split policy (configs/datasets/splits_v1.json): multitable episodes are split by machine layout; an export
    item's split or a recorder split that disagrees is a conflict (gate error), never silently re-labelled.
    Single-station episodes (no layout) keep their recorded split, normalised to train|heldout."""
    from . import skills as SK
    meta = ep["meta"]
    if SK.layout_of(meta):
        sp = SK.canonical_split(meta)
        item = SK.normalize_split(ep.get("split"))
        if sp["conflict"] is None and item is not None and item != sp["split"]:
            sp = dict(sp, conflict=f"export item split {ep.get('split')!r} != policy split {sp['split']!r}")
        return sp
    s = SK.normalize_split(ep.get("split") if ep.get("split") is not None else meta.get("split"))
    return {"policy": "recorded (single station)", "group": None, "split": s, "recorded": meta.get("split"), "conflict": None}


def acting_arm(ep: Dict[str, Any]) -> Optional[str]:
    """Acting arm of a one-arm skill, from explicit metadata only (export item skill.arms, else scene.goal.arm)."""
    arms = (ep.get("skill") or {}).get("arms")
    if arms and len(arms) == 1 and arms[0] in ("left", "right"):
        return arms[0]
    g = ((ep["meta"].get("scene") or {}).get("goal") or {}).get("arm")
    return g if g in ("left", "right") else None


def task_text(ep: Dict[str, Any]) -> Optional[str]:
    """Instruction used as the LeRobot task: the export item's skill instruction, else the recorded instruction; the
    acting arm is named whenever explicit metadata gives it (one multitask model serves both arms)."""
    from . import skills as SK
    t = (ep.get("skill") or {}).get("instruction") or instruction(ep["meta"])
    return SK.arm_instruction(t, acting_arm(ep)) if t else t


def effective_lighting(meta: Dict[str, Any]) -> Dict[str, Any]:
    """Lighting actually rendered. Multitable stages share ONE dome/key light per batch, so ``scene.lighting`` (each
    table's own draw) was stale on every table but the drawing one; the applied values are in
    ``multitable.lighting_applied``. Recorders from press-qa-v1 write the applied values into scene.lighting and keep
    the per-table draw as scene.lighting_sampled."""
    sc = meta.get("scene") or {}; mt = meta.get("multitable") if isinstance(meta.get("multitable"), dict) else None
    if mt is not None:
        ap = mt.get("lighting_applied")
        if ap is None:
            return {"lighting": None, "source": "missing", "scene_field_stale": None}
        return {"lighting": ap, "source": "multitable.lighting_applied", "scene_field_stale": sc.get("lighting") != ap}
    return {"lighting": sc.get("lighting"), "source": "scene.lighting", "scene_field_stale": False}


def action_problems(ep: Dict[str, Any]) -> List[str]:
    """Missing or invalid commanded actions/states on any kept step: non-finite values (missing arm actions export as
    NaN), gripper commands outside 0..1."""
    prof = profile_for(ep["meta"]); bad = []
    for k, row in enumerate(ep["rows"]):
        try:
            v = prof.values(row)
        except (KeyError, TypeError, ValueError) as e:
            bad.append(f"step {ep.get('start', 0) + k}: unreadable action/state ({type(e).__name__}: {e})"); continue
        if not np.isfinite(v["action"]).all():
            bad.append(f"step {ep.get('start', 0) + k}: action missing or non-finite"); continue
        if not np.isfinite(v["observation.state"]).all():
            bad.append(f"step {ep.get('start', 0) + k}: state non-finite"); continue
        if ep["meta"].get("robot") == "xarm7_bimanual":
            g = v["action"][[7, 15]]
            if (g < -1e-6).any() or (g > 1 + 1e-6).any():
                bad.append(f"step {ep.get('start', 0) + k}: gripper action outside 0..1 ({g.tolist()})")
    return bad


def numbering_problems(ep: Dict[str, Any]) -> List[str]:
    """Kept row k must be source step start+k: steps.jsonl ``i`` and frames/NNNNNN.npz agree and are contiguous."""
    s = ep.get("start", 0); out = []
    for k, row in enumerate(ep["rows"]):
        if row.get("i") != s + k:
            out.append(f"row {k}: step index {row.get('i')} != {s + k}"); break
    for k, f in enumerate(ep["frames"]):
        if Path(f).stem != f"{s + k:06d}":
            out.append(f"frame file {Path(f).name} at position {k} != {s + k:06d}.npz"); break
    return out


def contact_summary(ep: Dict[str, Any]) -> Dict[str, Any]:
    from crossbot.datagen import contact_log as CLG
    return CLG.summarize(ep["rows"])


CONTACT_REQUIRED_TASKS = {"press_button"}
ONE_ARM_SKILLS = {"press_button"}


def gate_episode(ep: Dict[str, Any], validate=None) -> Dict[str, Any]:
    """Dataset-content gate: structural validity (validate_episode), regular simulator clock at record_hz,
    complete labels and a natural-language instruction. Diagnostic exports report the result but do not require it."""
    meta, rows = ep["meta"], ep["rows"]
    errors, warns = [], []
    if validate is not None:
        v = validate(str(ep["dir"]))
        errors += [f"validate_episode: {e}" for e in v["errors"]]; warns += [f"validate_episode: {w}" for w in v["warnings"]]
    if meta.get("schema") != SCHEMA:
        errors.append(f"schema {meta.get('schema')!r} is not {SCHEMA}")
    hz = meta.get("record_hz")
    t = np.array([sim_time(r) if sim_time(r) is not None else np.nan for r in rows], float)
    gaps = []
    if not hz:
        errors.append("meta.record_hz missing")
    elif np.isnan(t).any():
        errors.append("simulator/sensor time missing on some steps")
    else:
        dt = np.diff(t); gaps = [int(i) + 1 for i in np.nonzero(np.abs(dt - 1.0 / hz) > 1e-3)[0]]
        if gaps:
            errors.append(f"{len(gaps)} step(s) off the {hz} Hz simulator clock (first at step {gaps[0]})")
    text = task_text(ep)
    if not text:
        errors.append("no natural-language instruction in meta")
    arm = acting_arm(ep)
    if meta.get("robot") == "xarm7_bimanual" and arm is None and (meta.get("task") in ONE_ARM_SKILLS or (ep.get("skill") or {}).get("name") in ONE_ARM_SKILLS):
        errors.append("one-arm skill without an explicit acting arm (scene.goal.arm / export item skill.arms)")
    if meta.get("robot") == "xarm7_bimanual" and arm is not None:
        from . import skills as SK
        named = SK.instruction_arm(text)
        if named != arm:
            errors.append(f"instruction {text!r} does not name the acting arm ({arm})")
    errors += [f"actions: {m}" for m in action_problems(ep)[:5]]
    errors += [f"frame numbering: {m}" for m in numbering_problems(ep)]
    li = effective_lighting(meta)
    if li["source"] == "missing":
        errors.append("multitable episode without multitable.lighting_applied: rendered lighting unknown")
    if meta.get("task") in CONTACT_REQUIRED_TASKS or (ep.get("skill") or {}).get("name") in CONTACT_REQUIRED_TASKS:
        cs = contact_summary(ep)
        if not cs["complete"]:
            errors.append(f"contact log missing: {cs['logged_steps']}/{cs['steps']} steps carry a {cs['version']} record")
        elif cs["unexpected_steps"]:
            errors.append(f"unexpected robot contact on {cs['unexpected_steps']} step(s), first at kept step {cs['first_unexpected_step']}: {cs['pair_kinds']}")
    lab = episode_labels(ep, diagnostic=False)
    if lab["success"] is None:
        errors.append("manifest has no success label")
    if lab["target_source"] == "unknown":
        errors.append("target_source not recorded (perception|privileged)")
    if lab["split"] is None:
        errors.append("split not recorded")
    if lab["split_policy"].get("conflict"):
        errors.append(f"split conflict: {lab['split_policy']['conflict']}")
    if lab["excluded_from_training"]:
        errors.append("episode is marked excluded_from_training")
    man = ep["manifest"]
    if man is None:
        errors.append("no manifest.json")
    elif man.get("frames") != ep.get("source_steps", len(rows)):
        errors.append(f"manifest frames {man.get('frames')} != {ep.get('source_steps', len(rows))} steps")
    if len(ep["frames"]) != len(rows):
        errors.append(f"{len(ep['frames'])} frame files for {len(rows)} steps")
    errors += first_frame_discontinuity(ep)
    if serving_required(meta):
        missing = {k for r in rows for k in ("fill", "lid", "acting_arm", "stage") if r.get(k) is None}
        if missing:
            errors.append(f"serving task: per-step {sorted(missing)} not recorded on every step")
        fs = full_serving_success(meta, man)
        if fs is None:
            errors.append("serving task: no explicit post-release lid verification in manifest.serving")
    return {"ok": not errors, "errors": errors, "warnings": warns, "gaps": gaps}


def first_frame_discontinuity(ep: Dict[str, Any], ratio: float = 5.0, abs_min: float = 10.0) -> List[str]:
    """Stale renders at episode start (render warm-up): a jump between frames 0-1 or 1-2 far above the steady
    frame-to-frame change of frames 3-7. Observed on datagen pilot_v1 handover a1: mean |dRGB| 67.6, 19.9, then ~1-2."""
    fr = ep["frames"]
    if len(fr) < 8:
        return []
    zs = [np.load(fr[i]) for i in range(8)]
    out = []
    for cam in ep["meta"]["cameras"]:
        a = [z[f"{cam}_rgb"].astype(np.int16) for z in zs]
        d = [float(np.abs(a[i + 1] - a[i]).mean()) for i in range(7)]
        steady = float(np.median(d[3:]))
        jumps = [i for i in (0, 1) if d[i] > max(ratio * steady, abs_min)]
        if jumps:
            out.append(f"{cam}: stale render at start (mean |dRGB| frames 0-3: {[round(x, 1) for x in d[:3]]}, steady {steady:.1f})")
    for z in zs:
        z.close()
    return out


# ----------------------------------------------------------------------------------------------- features
def build_features(ep: Dict[str, Any], variant: str) -> Dict[str, Dict[str, Any]]:
    if variant not in ("rgb", "rgbd", "rgbd_input"):
        raise ValueError(variant)
    meta = ep["meta"]; prof = profile_for(meta)
    feats: Dict[str, Dict[str, Any]] = {}
    for cam, cm in meta["cameras"].items():
        w, h = camera_size(cm)
        feats[f"observation.images.{cam}"] = {"dtype": "video", "shape": (h, w, 3), "names": ["height", "width", "channels"]}
        if variant == "rgbd":
            for key, _ in DEPTH_SUFFIXES:
                feats[f"observation.images.{cam}_{key}"] = {"dtype": "image", "shape": (h, w, 1), "names": ["height", "width", "channels"],
                                                            "info": {"is_depth_map": True, "depth_unit": "mm"}}
        if variant == "rgbd_input":
            feats[f"observation.images.{cam}_depth3"] = {"dtype": "image", "shape": (h, w, 3), "names": ["height", "width", "channels"],
                                                         "info": {"model_input_encoding": DEPTH3["name"]}}
    feats.update(prof.features())
    for cam in meta["cameras"]:
        feats[f"camera.{cam}.T_world_color"] = {"dtype": "float32", "shape": (16,), "names": [f"T{i}{j}" for i in range(4) for j in range(4)]}
        feats[f"camera.{cam}.K_color"] = {"dtype": "float32", "shape": (9,), "names": [f"K{i}{j}" for i in range(3) for j in range(3)]}
        if variant == "rgbd":
            feats[f"camera.{cam}.T_world_depth"] = {"dtype": "float32", "shape": (16,), "names": [f"T{i}{j}" for i in range(4) for j in range(4)]}
            feats[f"camera.{cam}.K_depth"] = {"dtype": "float32", "shape": (9,), "names": [f"K{i}{j}" for i in range(3) for j in range(3)]}
    feats["time.sim_s"] = {"dtype": "float32", "shape": (1,), "names": None}
    feats["time.wall_offset_s"] = {"dtype": "float32", "shape": (1,), "names": None}
    feats["time.gap_before"] = {"dtype": "int64", "shape": (1,), "names": None}
    feats["label.episode"] = {"dtype": "int64", "shape": (len(LABEL_NAMES),), "names": LABEL_NAMES}
    feats["aux.phase"] = {"dtype": "string", "shape": (1,), "names": None}
    feats["task.stage"] = {"dtype": "string", "shape": (1,), "names": None}
    feats["task.fill_fraction"] = {"dtype": "float32", "shape": (1,), "names": None}
    feats["task.lid_state"] = {"dtype": "int64", "shape": (1,), "names": None}
    feats["task.acting_arm"] = {"dtype": "int64", "shape": (1,), "names": None}
    feats["privileged.lid_pose"] = {"dtype": "float32", "shape": (7,), "names": ["x", "y", "z", "qw", "qx", "qy", "qz"]}
    # skill-first multitask fields (constant within an episode/segment; arm identity as an explicit mask)
    feats["skill.id"] = {"dtype": "int64", "shape": (1,), "names": None}
    feats["skill.arg"] = {"dtype": "int64", "shape": (1,), "names": None}
    adim = feats["action"]["shape"][0]
    feats["aux.action_mask"] = {"dtype": "float32", "shape": (adim,), "names": feats["action"]["names"]}
    feats["source.frame_index"] = {"dtype": "int64", "shape": (1,), "names": None}
    feats["aux.contact_unexpected"] = {"dtype": "int64", "shape": (1,), "names": None}     # -1 = not logged on this step
    return feats


def task_state(row: Dict[str, Any]) -> Dict[str, Any]:
    """Per-step task state from explicit recorder fields only (contract in docs/DATASETS.md); unknown otherwise."""
    fill = row.get("fill"); lid = row.get("lid"); arm = row.get("acting_arm")
    frac = fill.get("fraction") if isinstance(fill, dict) else None
    lstate = lid.get("state") if isinstance(lid, dict) else None
    pose = lid.get("pose") if isinstance(lid, dict) else None
    lp = np.r_[_vec(pose.get("pos"), 3), _vec(pose.get("quat"), 4)] if isinstance(pose, dict) else _vec(None, 7)
    return {"task.stage": str(row["stage"]) if row.get("stage") else "unknown",
            "task.fill_fraction": np.asarray([np.nan if frac is None else float(frac)], np.float32),
            "task.lid_state": np.asarray([LID_STATES.get(lstate, -1) if lstate is not None else -1], np.int64),
            "task.acting_arm": np.asarray([ARM_CODES.get(arm, -1) if arm is not None else -1], np.int64),
            "privileged.lid_pose": lp.astype(np.float32)}


def frame_dict(ep, prof, i: int, npz, variant: str, lab_vec: np.ndarray, t0_wall: float, offset_m: float, gaps: set) -> Dict[str, Any]:
    meta, row = ep["meta"], ep["rows"][i]
    f: Dict[str, Any] = {}
    for cam, cm in meta["cameras"].items():
        f[f"observation.images.{cam}"] = npz[f"{cam}_rgb"]
        Tc = T_color(row["T_world_cam"][cam])
        f[f"camera.{cam}.T_world_color"] = Tc.astype(np.float32).ravel()
        f[f"camera.{cam}.K_color"] = K3(cm["K_color"]).astype(np.float32).ravel()
        if variant == "rgbd":
            for key, src in DEPTH_SUFFIXES:
                a = npz[f"{cam}_{src}"]
                if a.dtype != np.uint16:
                    raise TypeError(f"{cam}_{src} must be uint16, got {a.dtype}")
                f[f"observation.images.{cam}_{key}"] = a[..., None]
            e = row["T_world_cam"][cam]
            Td = np.asarray(e["depth"], float).reshape(4, 4) if isinstance(e, dict) and "depth" in e else Tc @ T_color_depth(offset_m)
            f[f"camera.{cam}.T_world_depth"] = Td.astype(np.float32).ravel()
            f[f"camera.{cam}.K_depth"] = K3(cm["K_depth"]).astype(np.float32).ravel()
        if variant == "rgbd_input":
            f[f"observation.images.{cam}_depth3"] = depth3(npz[f"{cam}_aligned_mm"])
    f.update(prof.values(row))
    st = sim_time(row)
    f["time.sim_s"] = np.asarray([np.nan if st is None else st], np.float32)
    f["time.wall_offset_s"] = np.asarray([row["t_wall"] - t0_wall], np.float32)
    f["time.gap_before"] = np.asarray([1 if i in gaps else 0], np.int64)
    f["label.episode"] = lab_vec
    f["aux.phase"] = str(row.get("phase") or "")
    f.update(task_state(row))
    sk = ep.get("skill") or {}
    f["skill.id"] = np.asarray([sk.get("id", -1)], np.int64)
    f["skill.arg"] = np.asarray([sk.get("arg", -1)], np.int64)
    f["aux.action_mask"] = action_mask(f["action"].shape[0], meta, sk.get("arms"))
    f["source.frame_index"] = np.asarray([ep.get("start", 0) + i], np.int64)
    if row.get("i") != ep.get("start", 0) + i:
        raise ValueError(f"{ep['dir'].name}: kept row {i} is source step {row.get('i')}, expected {ep.get('start', 0) + i}")
    c = row.get("contacts")
    f["aux.contact_unexpected"] = np.asarray([int(c.get("unexpected", 0)) if isinstance(c, dict) else -1], np.int64)
    f["task"] = task_text(ep) or f"{meta.get('task', 'unknown')} ({meta.get('variant', '')})"
    return f


def action_mask(adim: int, meta, arms) -> np.ndarray:
    """1 where the action dims belong to an acting arm, 0 for an arm that must stay still (bimanual xArm: 8 dims per
    arm, left first). Unknown arms -> all ones (no masking claimed)."""
    m = np.ones(adim, np.float32)
    if meta.get("robot") == "xarm7_bimanual" and arms and adim == 16:
        m[:] = 0
        for a in arms:
            m[{"left": 0, "right": 8}[a]:{"left": 8, "right": 16}[a]] = 1
    return m


def load_item(item) -> Dict[str, Any]:
    """An export item is an episode dir or {"dir", "start", "end", "skill": {name,id,arg,arms,instruction},
    "verifier": {...}, "split_group", "split"}. A segment keeps the source rows/frames [start, end) untouched:
    original simulator timestamps stay in time.sim_s and the source row index in source.frame_index."""
    if not isinstance(item, dict):
        ep = load_episode(item); ep.update(start=0, end=len(ep["rows"]), source_steps=len(ep["rows"])); return ep
    ep = load_episode(item["dir"]); n = len(ep["rows"])
    s, e = int(item.get("start", 0)), int(item.get("end", n) if item.get("end") is not None else n)
    if not 0 <= s < e <= n:
        raise ValueError(f"bad segment [{s},{e}) of {n}")
    ep["rows"], ep["frames"] = ep["rows"][s:e], ep["frames"][s:e]
    ep.update(start=s, end=e, source_steps=n, skill=item.get("skill"), verifier=item.get("verifier"),
              split_group=item.get("split_group"), split=item.get("split"), segment_kind=item.get("segment_kind"))
    return ep


# ----------------------------------------------------------------------------------------------- export
def _git_head(repo: Path) -> Optional[str]:
    try:
        return subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10).stdout.strip() or None
    except Exception:
        return None


def episode_provenance(ep, lab, gate, variant) -> Dict[str, Any]:
    meta, man = ep["meta"], ep["manifest"] or {}
    keep = ("episode", "schema", "source", "robot", "created", "task", "variant", "index", "attempt", "seed", "split",
            "calibration_id", "record_hz", "physics_hz", "expert", "instruction", "instruction_template", "notes", "recording_starts")
    return {**{k: meta.get(k) for k in keep if k in meta},
            "source_dir": str(ep["dir"]), "meta_sha256": sha256_file(ep["dir"] / "meta.json"),
            "manifest_sha256": sha256_file(ep["dir"] / "manifest.json") if (ep["dir"] / "manifest.json").exists() else None,
            "raw_total_bytes": man.get("total_bytes"), "frames": len(ep["rows"]),
            "labels": {k: v for k, v in lab.items() if k != "vector"}, "gate": gate,
            "privileged_fields": ep["rows"][0].get("privileged_fields") if ep["rows"] else None,
            "scene": meta.get("scene"), "cup_asset_spawn_config": meta.get("cup_asset"),
            "serving_required": serving_required(meta), "manifest_serving": man.get("serving"), "variant_export": variant,
            "source_episode_id": f"{meta.get('episode')}@{sha256_file(ep['dir'] / 'manifest.json')[:16]}" if (ep["dir"] / "manifest.json").exists() else meta.get("episode"),
            "segment": {"start": ep.get("start", 0), "end": ep.get("end"), "source_steps": ep.get("source_steps")},
            "skill": ep.get("skill"), "verifier": ep.get("verifier"), "split_group": ep.get("split_group"),
            "segment_kind": segment_kind(ep), "instruction_effective": task_text(ep), "acting_arm": acting_arm(ep),
            "split_policy": lab.get("split_policy"), "lighting_effective": effective_lighting(meta), "contacts": contact_summary(ep)}


def export(episode_dirs: Iterable, root, repo_id: str, variant: str, diagnostic: bool = True, validate=None,
           depth_offset_m: float = DEFAULT_RGB_TO_DEPTH_OFFSET_M, image_writer_threads: int = 8,
           max_frames: Optional[int] = None, repo_dir: Optional[Path] = None, parquet_zstd_level: Optional[int] = 9) -> Dict[str, Any]:
    """Write one LeRobot v3 dataset at ``root`` from crossbot episodes (all must share robot, cameras and fps).
    With ``diagnostic=False`` every episode must pass ``gate_episode``; otherwise gate results are recorded only."""
    import lerobot
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, CODEBASE_VERSION
    t_start = time.time()
    eps = [load_item(d) for d in episode_dirs]
    if not eps:
        raise ValueError("no episodes")
    gates = [gate_episode(e, validate) for e in eps]
    if not diagnostic:
        bad = [(e["dir"].name, g["errors"]) for e, g in zip(eps, gates) if not g["ok"]]
        if bad:
            raise ValueError(f"dataset-content gate failed: {bad}")
    feats = build_features(eps[0], variant)
    for e in eps[1:]:
        if build_features(e, variant) != feats:
            raise ValueError(f"{e['dir'].name}: features differ from {eps[0]['dir'].name}")
    fps = int(eps[0]["meta"]["record_hz"])
    if any(int(e["meta"]["record_hz"]) != fps for e in eps):
        raise ValueError("mixed record_hz")
    root = Path(root)
    ds = LeRobotDataset.create(repo_id=repo_id, fps=fps, features=feats, root=root, robot_type=eps[0]["meta"]["robot"],
                               use_videos=True, image_writer_threads=image_writer_threads)
    prov, per_ep = [], []
    for k, (ep, gate) in enumerate(zip(eps, gates)):
        prof = profile_for(ep["meta"]); lab = episode_labels(ep, diagnostic)
        t0 = ep["rows"][0]["t_wall"]; gaps = set(gate["gaps"]); te = time.time()
        n = len(ep["rows"]) if max_frames is None else min(max_frames, len(ep["rows"]))
        for i in range(n):
            with np.load(ep["frames"][i]) as z:
                ds.add_frame(frame_dict(ep, prof, i, z, variant, lab["vector"], t0, depth_offset_m, gaps))
        ds.save_episode()
        prov.append({"episode_index": k, **episode_provenance(ep, lab, gate, variant), "exported_frames": n})
        per_ep.append({"episode": ep["dir"].name, "frames": n, "seconds": round(time.time() - te, 2)})
    ds.finalize()
    recompress = recompress_data_files(root, "zstd", parquet_zstd_level) if parquet_zstd_level else None
    cams = {cam: {"K_color": K3(cm["K_color"]).tolist(), "K_depth": K3(cm["K_depth"]).tolist() if "K_depth" in cm else None,
                  "size_wh": list(camera_size(cm)), "model": cm.get("model"), "mount": cm.get("mount"),
                  "T_color_depth": T_color_depth(depth_offset_m).tolist(),
                  "T_color_depth_source": "d435i_profile.json rgb_to_depth_offset_m; alignment.py X_colour = X_depth - tx",
                  "pose_frame": "colour OPTICAL frame (+Z forward, +Y down) in world, at capture time",
                  "depth": {"dtype": "uint16", "unit": "mm", "zero": "invalid / no return", "raw_frame": "depth optical", "aligned_frame": "colour optical"}}
            for cam, cm in eps[0]["meta"]["cameras"].items()}
    m = root / "meta"
    (m / "crossbot_cameras.json").write_text(json.dumps(cams, indent=1))
    with open(m / "crossbot_episodes.jsonl", "w") as fh:
        for p in prov:
            fh.write(json.dumps(p, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else str(o)) + "\n")
    export_info = {"converter": CONVERTER_VERSION, "converter_commit": _git_head(repo_dir) if repo_dir else None,
                   "lerobot": getattr(lerobot, "__version__", None), "codebase_version": CODEBASE_VERSION,
                   "variant": variant, "depth_input_encoding": DEPTH3 if variant == "rgbd_input" else None, "diagnostic": diagnostic, "repo_id": repo_id, "fps": fps,
                   "label_names": LABEL_NAMES, "target_source_code": TARGET_SOURCE_CODE, "lid_state_code": LID_STATES, "acting_arm_code": ARM_CODES,
                   "privileged_note": profile_for(eps[0]["meta"]).privileged_note,
                   "parquet_recompress": recompress, "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "seconds": round(time.time() - t_start, 2),
                   "episodes": per_ep}
    (m / "crossbot_export.json").write_text(json.dumps(export_info, indent=1))
    return export_info


def recompress_data_files(root, codec: str = "zstd", level: int = 9) -> Dict[str, int]:
    """Rewrite data/*.parquet with a stronger codec, row group by row group (LeRobot writes one row group per
    episode with snappy, hard-coded). Cell values (including the raw uint16 TIFF depth bytes) are untouched, the
    schema and its Hugging Face features metadata are preserved, so LeRobotDataset reads the result unchanged."""
    import pyarrow.parquet as pq
    before = after = 0
    for p in sorted((Path(root) / "data").rglob("*.parquet")):
        before += p.stat().st_size
        tmp = p.with_suffix(".parquet.tmp")
        with open(p, "rb") as fh:          # handle closed before replace (Windows cannot replace an open file)
            src = pq.ParquetFile(fh)
            with pq.ParquetWriter(tmp, schema=src.schema_arrow, compression=codec, compression_level=level, use_dictionary=True) as w:
                for g in range(src.num_row_groups):
                    t = src.read_row_group(g)
                    w.write_table(t, row_group_size=t.num_rows or None)
            del src
        tmp.replace(p); after += p.stat().st_size
    return {"before_bytes": before, "after_bytes": after}
