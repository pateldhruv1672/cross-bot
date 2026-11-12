"""Button instance identity on a coffee-machine panel, from MEASURED button poses only.

SAM 3 "button" masks include caps that are not panel buttons (v3 capture: portafilter knob, drip tray; 49 extra
instances in 25 frames). Picking the top-confidence button is unsafe. identify_buttons() therefore:

 1. takes gated button observations (target_gate "button": cap-sized, measured, unoccluded, small sigma);
 2. finds the single horizontal row whose members are collinear, share an outward normal and sit on integer multiples
    of the panel pitch (RANSAC over pairs; a tie between rows refuses);
 3. requires exactly the model's number of slots, one instance per slot, contiguous;
 4. orders slots left->right as seen facing the panel (viewer-right = up x outward normal) and assigns names from a
    calibrated PanelModel.

Anything else refuses with a reason (incomplete_row, duplicate_slot, extra_inline_instance, ambiguous_row,
inconsistent_normals, ...). Off-row instances are returned as rejected false positives, never silently dropped.

Two identities are kept SEPARATE:
  * geometric slot ids ("slot_0" .. "slot_5", left->right facing the panel): what the measurement supports. Usable for
    evaluation only.
  * semantic command identity ("one_cup", ...): comes ONLY from a PanelModel whose mapping has been verified against the
    real machine (printed labels/icons or a calibration record). identify_buttons() never emits semantic names for an
    unverified model, and press_target() - the only API that turns a command into a press pose - refuses unless the
    model is verified AND press readiness is enabled. Readiness is OFF (PRESS_READINESS_ENABLED = False) until a held-out
    true-visible capture passes; nothing in this module actuates anything.

PanelModel is a machine-intrinsic, panel-relative description (button count, order, pitch), not a world pose and not a
layout target. There is no text/icon reading here. Note for evaluation: MAGNIFICA_PANEL and the v3 evaluation labels
come from the same station asset, so "slot order matches asset labels" is a CIRCULAR consistency check, not proof of
real-machine semantics.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

IDENTITY_SCHEMA = "crossbot-perception/panel-identity-v2"
PRESS_SCHEMA = "crossbot-perception/press-target-v1"
# Actual press readiness. Stays False until a held-out capture with true-visible targets passes (perception v3 plan,
# Phase A/B) AND the panel model is verified on the real machine. Changing it is a reviewed code change, not a flag.
PRESS_READINESS_ENABLED = False


@dataclass(frozen=True)
class PanelModel:
    model_id: str
    names_left_to_right: Tuple[str, ...]     # as seen facing the panel, world up = image up
    pitch_m: float
    pitch_tol_m: float = 0.005
    line_tol_m: float = 0.006
    normal_tol_deg: float = 25.0
    max_row_tilt_deg: float = 10.0
    max_sigma_m: float = 0.010
    merge_radius_m: float = 0.003            # same cap detected twice (e.g. two prompts): keep the lower-sigma one
    source: str = ""
    verified: bool = False
    verification: str = ""                    # evidence for verified=True (e.g. calibration record id); required

# Magnifica station panel: 6 face buttons in one horizontal row, 25.6 mm pitch. Source: machine asset geometry in the
# coffee station (coffee d7bac6d, panel frame). NOT verified against the real machine's printed labels: semantic names
# are therefore never emitted and press_target() refuses. Verification needs real-machine evidence, not this asset.
MAGNIFICA_PANEL = PanelModel("magnifica_6btn_v1",
                             ("power", "one_cup", "two_cups", "hot_water_steam", "rinse", "ground_coffee"),
                             pitch_m=0.0256, source="coffee station asset d7bac6d (panel-relative)", verified=False)


@dataclass(frozen=True)
class PanelIdentity:
    status: str                                   # slots_identified | refused   (never a semantic claim by itself)
    reason: str
    slots: Tuple[Tuple[str, int], ...]            # ("slot_k", index into the input list), k left->right facing the panel
    rejected: Tuple[Tuple[int, str], ...]         # (index, reason)
    fit: Tuple[Tuple[str, Any], ...] = ()
    model_id: str = ""
    model_verified: bool = False
    semantic: Tuple[Tuple[str, int], ...] = ()    # (command name, index): ONLY for a verified model, else empty
    semantic_status: str = "unverified_model"     # verified | unverified_model | not_identified
    schema: str = IDENTITY_SCHEMA

    def to_record(self) -> Dict[str, Any]:
        return {"schema": self.schema, "status": self.status, "reason": self.reason, "slots": dict(self.slots),
                "semantic": dict(self.semantic), "semantic_status": self.semantic_status,
                "rejected": [list(r) for r in self.rejected], "fit": dict(self.fit), "model_id": self.model_id,
                "model_verified": self.model_verified}


def model_is_verified(model: PanelModel) -> bool:
    return bool(model.verified and model.verification.strip())


def _refuse(reason, rejected=(), fit=(), model=None):
    return PanelIdentity("refused", reason, (), tuple(rejected), tuple(fit), model.model_id if model else "",
                         bool(model and model_is_verified(model)), (), "not_identified")


def identify_buttons(observations: Sequence[Any], model: PanelModel = MAGNIFICA_PANEL, up=(0.0, 0.0, 1.0)) -> PanelIdentity:
    up = np.asarray(up, float) / np.linalg.norm(up)
    N = len(model.names_left_to_right)
    obs = list(observations)
    rejected: List[Tuple[int, str]] = []
    keep = []
    for k, o in enumerate(obs):
        if o.surface_normal is None:
            rejected.append((k, "normal_unavailable")); continue
        if float(np.linalg.norm(o.sigma_pos_m)) > model.max_sigma_m:
            rejected.append((k, "uncertain")); continue
        keep.append(k)
    merged = []
    for k in sorted(keep, key=lambda k: float(np.linalg.norm(obs[k].sigma_pos_m))):
        if any(float(np.linalg.norm(np.asarray(obs[k].position) - np.asarray(obs[m].position))) < model.merge_radius_m for m in merged):
            rejected.append((k, "merged_duplicate")); continue
        merged.append(k)
    keep = sorted(merged)
    if len(keep) < 2:
        return _refuse("incomplete_row", rejected, (("n_candidates", len(keep)),), model)
    P = {k: np.asarray(obs[k].position, float) for k in keep}
    Nn = {k: np.asarray(obs[k].surface_normal, float) / np.linalg.norm(obs[k].surface_normal) for k in keep}
    rows = {}
    for i, j in itertools.combinations(keep, 2):
        v = P[j] - P[i]; dist = float(np.linalg.norm(v))
        s = round(dist / model.pitch_m)
        if s < 1 or s > N - 1 or abs(dist - s * model.pitch_m) > model.pitch_tol_m * s:
            continue
        d = v / dist
        if abs(float(d @ up)) > math.sin(math.radians(model.max_row_tilt_deg)):
            continue
        if math.degrees(math.acos(max(-1.0, min(1.0, float(Nn[i] @ Nn[j]))))) > model.normal_tol_deg:
            continue
        inl = []
        for k in keep:
            w = P[k] - P[i]; t = float(w @ d); perp = float(np.linalg.norm(w - t * d))
            slot = round(t / model.pitch_m)
            if perp <= model.line_tol_m and abs(t - slot * model.pitch_m) <= model.pitch_tol_m \
                    and math.degrees(math.acos(max(-1.0, min(1.0, float(Nn[k] @ Nn[i]))))) <= model.normal_tol_deg:
                inl.append((k, slot, t))
        key = frozenset(x[0] for x in inl)
        if key not in rows:
            rows[key] = (inl, i, d)
    if not rows:
        return _refuse("no_row", rejected, (("n_candidates", len(keep)),), model)
    top = max(len(k) for k in rows)
    best_sets = [k for k in rows if len(k) == top]
    if len(best_sets) > 1:
        return _refuse("ambiguous_row", rejected, (("n_inliers", top), ("n_rows_tied", len(best_sets))), model)
    inl, i0, d = rows[best_sets[0]]
    members = {x[0] for x in inl}
    rejected += [(k, "off_row") for k in keep if k not in members]
    slots: Dict[int, List[int]] = {}
    for k, s_, _ in inl:
        slots.setdefault(s_, []).append(k)
    fit = [("n_inliers", len(inl)), ("n_slots", len(slots)), ("slot_span", max(slots) - min(slots) + 1)]
    if any(len(v) > 1 for v in slots.values()):
        return _refuse("duplicate_slot", rejected, fit, model)
    span = max(slots) - min(slots) + 1
    if span != len(slots):
        return _refuse("non_contiguous_row", rejected, fit, model)
    if len(slots) < N:
        return _refuse("incomplete_row", rejected, fit, model)
    if len(slots) > N:
        return _refuse("extra_inline_instance", rejected, fit, model)
    n_out = np.mean([Nn[k] for k in members], 0); n_out /= np.linalg.norm(n_out)
    right = np.cross(up, n_out); rn = float(np.linalg.norm(right))
    if rn < 0.5:
        return _refuse("panel_normal_vertical", rejected, fit, model)
    right /= rn
    if abs(float(d @ right)) < math.cos(math.radians(20.0)):
        return _refuse("row_not_across_viewer", rejected, fit, model)
    sign = 1.0 if float(d @ right) > 0 else -1.0
    order = sorted(slots, key=lambda s_: sign * s_)
    slot_ids = tuple((f"slot_{n}", slots[s_][0]) for n, s_ in enumerate(order))
    resid = [float(np.linalg.norm((P[k] - P[i0]) - ((P[k] - P[i0]) @ d) * d)) for k in members]
    fit += [("line_residual_max_m", round(max(resid), 4)), ("outward_normal", [round(float(x), 3) for x in n_out])]
    verified = model_is_verified(model)
    semantic = tuple((model.names_left_to_right[n], k) for n, (_, k) in enumerate(slot_ids)) if verified else ()
    return PanelIdentity("slots_identified", "ok", slot_ids, tuple(rejected), tuple(fit), model.model_id, verified,
                         semantic, "verified" if verified else "unverified_model")


@dataclass(frozen=True)
class PressDecision:
    actionable: bool
    command: str
    reason: str
    T_world_press: Optional[Tuple[Tuple[float, ...], ...]] = None
    obs_id: str = ""
    schema: str = PRESS_SCHEMA

    def to_record(self) -> Dict[str, Any]:
        return {"schema": self.schema, "actionable": self.actionable, "command": self.command, "reason": self.reason,
                "T_world_press": self.T_world_press, "obs_id": self.obs_id}


def press_target(command: str, identity: PanelIdentity, observations: Sequence[Any],
                 model: PanelModel = MAGNIFICA_PANEL) -> PressDecision:
    """The ONLY path from a semantic command ("one_cup") to a press pose. Fail-closed, never actuates. Refuses unless:
    press readiness is enabled, the model is verified (with evidence), the identity came from that model with semantic
    status 'verified', and the command maps to exactly one measured instance with a press frame."""
    if not PRESS_READINESS_ENABLED:
        return PressDecision(False, command, "press_readiness_off_pending_held_out_true_visible_capture")
    if not model_is_verified(model):
        return PressDecision(False, command, "panel_model_unverified")
    if identity.status != "slots_identified" or identity.semantic_status != "verified" or identity.model_id != model.model_id:
        return PressDecision(False, command, "semantic_identity_not_verified")
    sem = dict(identity.semantic)
    if command not in sem or list(model.names_left_to_right).count(command) != 1:
        return PressDecision(False, command, "unknown_or_ambiguous_command")
    o = observations[sem[command]]
    try:
        T = o.grasp("press")
    except Exception:
        return PressDecision(False, command, "no_press_frame")
    return PressDecision(True, command, "ok", tuple(tuple(float(v) for v in row) for row in np.asarray(T)),
                         str(getattr(o, "obs_id", "")))


def request_press(command: str, identity: PanelIdentity, observations: Sequence[Any], execute,
                  model: PanelModel = MAGNIFICA_PANEL) -> PressDecision:
    """Consumer helper: calls execute(decision) only for an actionable decision. With readiness OFF or an unverified
    model this performs ZERO calls (tested)."""
    dec = press_target(command, identity, observations, model)
    if dec.actionable:
        execute(dec)
    return dec
