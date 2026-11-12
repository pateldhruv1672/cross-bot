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

PanelModel is a machine-intrinsic, panel-relative description (button count, order, pitch), not a world pose and not a
layout target. Names come only from it: there is no text/icon reading, so a model that has not been verified against
the real machine's printed labels must be treated as an assumption (model.verified=False is reported).
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

IDENTITY_SCHEMA = "crossbot-perception/panel-identity-v1"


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


# Magnifica station panel: 6 face buttons in one horizontal row, 25.6 mm pitch. Source: machine asset geometry in the
# coffee station (coffee d7bac6d, panel frame). NOT yet verified against the real machine's printed labels.
MAGNIFICA_PANEL = PanelModel("magnifica_6btn_v1",
                             ("power", "one_cup", "two_cups", "hot_water_steam", "rinse", "ground_coffee"),
                             pitch_m=0.0256, source="coffee station asset d7bac6d (panel-relative)", verified=False)


@dataclass(frozen=True)
class PanelIdentity:
    status: str                                   # identified | refused
    reason: str
    assignments: Tuple[Tuple[str, int], ...]      # (name, index into the input list)
    rejected: Tuple[Tuple[int, str], ...]         # (index, reason)
    fit: Tuple[Tuple[str, Any], ...] = ()
    model_id: str = ""
    model_verified: bool = False
    schema: str = IDENTITY_SCHEMA

    def to_record(self) -> Dict[str, Any]:
        return {"schema": self.schema, "status": self.status, "reason": self.reason, "assignments": dict(self.assignments),
                "rejected": [list(r) for r in self.rejected], "fit": dict(self.fit), "model_id": self.model_id,
                "model_verified": self.model_verified}


def _refuse(reason, rejected=(), fit=(), model=None):
    return PanelIdentity("refused", reason, (), tuple(rejected), tuple(fit), model.model_id if model else "",
                         bool(model and model.verified))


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
    assign = tuple((model.names_left_to_right[n], slots[s_][0]) for n, s_ in enumerate(order))
    resid = [float(np.linalg.norm((P[k] - P[i0]) - ((P[k] - P[i0]) @ d) * d)) for k in members]
    fit += [("line_residual_max_m", round(max(resid), 4)), ("outward_normal", [round(float(x), 3) for x in n_out])]
    return PanelIdentity("identified", "ok", assign, tuple(rejected), tuple(fit), model.model_id, model.verified)
