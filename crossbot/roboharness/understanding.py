"""Understanding skills (paper Sec. 4.1, App. C.1). Outputs are complementary EVIDENCE about applicability, not
calibrated success estimates; the agent interprets them together with policy cards and the execution log.

  uncertainty     mean / variance of estimated object poses over a sliding window (temporal stability)
  visual_context  similarity of the current observation to the policy's memory (SigLIP2 + DINOv2)
  semantic        similarity of the instruction / candidate subtask to the policy's memory (BGE)
  input_quality   exposure, sharpness (Laplacian variance), contrast (grey std), entropy -> combined score
  compatibility   distance of the current robot state to the memory-supported region + local progress score
"""
from __future__ import annotations
from collections import defaultdict, deque
from typing import Any, Dict, List, Optional, Sequence
import numpy as np

from .memory import EpisodicBank, _unit

QUALITY_DEFAULTS = {"dark": 0.05, "bright": 0.95, "sharp_ref": 300.0, "contrast_ref": 0.25,
                    "weights": {"exposure": 1.0, "sharpness": 1.0, "contrast": 1.0, "entropy": 1.0}}


class UncertaintyAssessment:
    def __init__(self, window: int = 10):
        self.window = window
        self.buf: Dict[str, deque] = defaultdict(lambda: deque(maxlen=self.window))

    def push(self, poses: Dict[str, Dict[str, Sequence[float]]]) -> None:
        for k, p in (poses or {}).items():
            q = np.asarray(p.get("quat", [1, 0, 0, 0]), float)
            self.buf[k].append((np.asarray(p["pos"], float), q / max(np.linalg.norm(q), 1e-12)))

    def assess(self) -> Dict[str, Dict[str, Any]]:
        out = {}
        for k, b in self.buf.items():
            P = np.stack([x[0] for x in b]); Q = np.stack([x[1] for x in b])
            qm = Q[0]; dots = np.abs(Q @ qm); ang = 2 * np.degrees(np.arccos(np.clip(dots, -1, 1)))
            out[k] = {"n": len(b), "pos_mean": P.mean(0).round(4).tolist(), "pos_var": P.var(0).tolist(),
                      "pos_std_m": float(np.sqrt(P.var(0).sum())), "rot_std_deg": float(ang.std())}
        return out


def _gray(img: np.ndarray) -> np.ndarray:
    img = np.asarray(img, np.float32)
    if img.ndim == 3:
        img = img[..., :3] @ np.array([0.299, 0.587, 0.114], np.float32)
    return img / 255.0 if img.max() > 1.0 else img


def input_quality(img: np.ndarray, cfg: Optional[Dict] = None) -> Dict[str, float]:
    c = dict(QUALITY_DEFAULTS, **(cfg or {}))
    g = _gray(img)
    mean = float(g.mean()); dark = float((g < c["dark"]).mean()); bright = float((g > c["bright"]).mean())
    lap = (-4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:])
    sharp = float(lap.var() * 255.0 ** 2)
    contrast = float(g.std())
    hist, _ = np.histogram(g, bins=256, range=(0.0, 1.0)); p = hist / max(hist.sum(), 1); p = p[p > 0]
    entropy = float(-(p * np.log2(p)).sum())
    scores = {"exposure": max(0.0, 1.0 - 2 * abs(mean - 0.5)) * (1.0 - dark - bright),
              "sharpness": min(1.0, sharp / c["sharp_ref"]), "contrast": min(1.0, contrast / c["contrast_ref"]),
              "entropy": entropy / 8.0}
    w = c["weights"]; overall = sum(w[k] * scores[k] for k in scores) / sum(w.values())
    return {"mean_intensity": mean, "frac_dark": dark, "frac_bright": bright, "laplacian_var": sharp,
            "contrast_std": contrast, "entropy_bits": entropy, **{f"score_{k}": float(v) for k, v in scores.items()},
            "quality": float(overall)}


def visual_context(bank: Optional[EpisodicBank], o_emb: Dict[str, np.ndarray], alpha: float, k: int = 8,
                   subtask: Optional[str] = None) -> Dict[str, Any]:
    if bank is None or len(bank) == 0:
        return {"available": False}
    idx = None
    if subtask is not None and subtask in bank.subtasks:
        idx = np.nonzero(bank.sub_of == bank.subtasks.index(subtask))[0]
    s = bank.sim_vis(o_emb, alpha, idx)
    top = np.sort(s)[::-1][:k]
    return {"available": True, "topk_mean": float(top.mean()), "max": float(top[0]), "k": int(len(top)),
            "restricted_to_subtask": idx is not None}


def semantic_context(bank: Optional[EpisodicBank], text_emb: np.ndarray, card_emb: Optional[np.ndarray] = None) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if bank is not None and len(bank.subtasks):
        sims = bank.sub_text @ _unit(text_emb)
        j = int(np.argmax(sims))
        out.update({"memory_max": float(sims[j]), "nearest_memory_subtask": bank.subtasks[j]})
    if card_emb is not None:
        out["card_similarity"] = float(np.asarray(card_emb) @ _unit(text_emb))
    out["available"] = bool(out)
    return out


class Understanding:
    """Bundles the five skills; one call returns evidence for every candidate policy for subtask g."""
    def __init__(self, encoders, banks: Dict[str, EpisodicBank], bridge, cfg: Optional[Dict] = None):
        self.enc, self.banks, self.bridge = encoders, banks, bridge
        self.cfg = cfg or {}
        self.unc = UncertaintyAssessment(int(self.cfg.get("pose_window", 10)))
        self._text_cache: Dict[str, np.ndarray] = {}

    def text_emb(self, s: str) -> np.ndarray:
        if s not in self._text_cache:
            self._text_cache[s] = self.enc.text([s])[0]
        return self._text_cache[s]

    def observe_poses(self, poses) -> None:
        self.unc.push(poses)

    def assess(self, obs, subtask: str, candidates: Sequence[str], card_text: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
        o_emb = self.enc.image([obs.images[c] for c in obs.cameras])
        g = self.text_emb(subtask)
        quality = {c: input_quality(obs.images[c], self.cfg.get("quality")) for c in obs.cameras}
        per, models = {}, {}
        for p in candidates:
            bank = self.banks.get(p)
            model = self.bridge.build(bank, subtask, g, o_emb) if bank is not None and len(bank) else None
            models[p] = model
            per[p] = {"visual_context": visual_context(bank, o_emb, self.bridge.cfg["alpha"], int(self.cfg.get("vis_k", 8)), subtask),
                      "semantic_context": semantic_context(bank, g, self.text_emb(card_text[p]) if card_text and p in card_text else None),
                      "state_compatibility": self.bridge.compatibility(model, obs.state_raw)}
        return {"subtask": subtask, "input_quality": quality, "uncertainty": self.unc.assess(), "per_policy": per,
                "_o_emb": o_emb, "_g_emb": g, "_models": models}
