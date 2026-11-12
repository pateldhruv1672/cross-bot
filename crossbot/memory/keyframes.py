"""Linked keyframe bank (MessyMem Sec. 3.3 / App. B.2).

Interaction keyframes (pre/during/post/peak) are always kept; perception keyframes (scene_graph_delta) are
filtered for blank, blurry and near-duplicate frames.
"""
from __future__ import annotations
import hashlib, os, time, uuid
from typing import Dict, List, Optional
import numpy as np
from .schema import Keyframe, INTERACTION_TRIGGERS


def _thumb(img: np.ndarray, size=(32, 18)) -> np.ndarray:
    h, w = img.shape[:2]
    ys = (np.linspace(0, h - 1, size[1])).astype(int); xs = (np.linspace(0, w - 1, size[0])).astype(int)
    g = img[ys][:, xs].astype(np.float32)
    return g.mean(axis=2) if g.ndim == 3 else g


def is_blank_or_blurry(img: np.ndarray, std_min=4.0, lap_min=2.0) -> bool:
    g = img.mean(axis=2) if img.ndim == 3 else img.astype(np.float32)
    if g.std() < std_min:
        return True
    lap = np.abs(4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:])
    return float(lap.var()) < lap_min


class KeyframeBank:
    def __init__(self, root: Optional[str] = None, dup_threshold: float = 6.0):
        self.frames: Dict[str, Keyframe] = {}
        self.root = root
        self.dup_threshold = dup_threshold
        self._thumbs: Dict[str, np.ndarray] = {}

    def add(self, kf: Keyframe, image: Optional[np.ndarray] = None) -> Optional[Keyframe]:
        """Returns the stored keyframe, or None if a perception frame was filtered out."""
        if image is not None and kf.trigger not in INTERACTION_TRIGGERS:
            if is_blank_or_blurry(image):
                return None
            th = _thumb(image)
            for other in self._thumbs.values():
                if other.shape == th.shape and float(np.abs(other - th).mean()) < self.dup_threshold:
                    return None
            self._thumbs[kf.frame_id] = th
        elif image is not None:
            self._thumbs[kf.frame_id] = _thumb(image)
        if image is not None and self.root and not kf.image_path:
            os.makedirs(self.root, exist_ok=True)
            p = os.path.join(self.root, kf.frame_id + ".npy"); np.save(p, image); kf.image_path = p
        self.frames[kf.frame_id] = kf
        return kf

    @staticmethod
    def new_id() -> str:
        return uuid.uuid4().hex[:16]

    def linked_to(self, node_ids) -> List[Keyframe]:
        s = set(node_ids)
        return [k for k in self.frames.values() if s & set(k.scene_graph_nodes)]

    def matching_labels(self, tokens) -> List[Keyframe]:
        toks = {t.lower() for t in tokens}
        out = []
        for k in self.frames.values():
            words = set(" ".join([*(l.get("label", "") for l in k.labels), *k.tags, k.caption]).lower().replace("_", " ").split())
            if toks & words:
                out.append(k)
        return out

    def recent_interactions(self, n: int) -> List[Keyframe]:
        ks = [k for k in self.frames.values() if k.trigger in INTERACTION_TRIGGERS]
        return sorted(ks, key=lambda k: k.timestamp, reverse=True)[:n]
