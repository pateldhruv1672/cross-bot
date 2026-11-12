"""Segmenter interface. The learned implementation is segmenter_sam3 (official Meta SAM 3). FixtureSegmenter returns
explicit, hand-authored detections for tests; it is never a fallback for missing SAM 3 weights."""
from __future__ import annotations

from typing import Dict, List, Protocol, Sequence

import numpy as np

from .types import Detection2D


class Segmenter(Protocol):
    name: str

    def segment(self, rgb: np.ndarray, concepts: Sequence[str]) -> List[Detection2D]: ...


class FixtureSegmenter:
    """Test fixture: detections keyed by frame key ("<robot>/<sensor>@<stamp>") or "*"."""
    name = "fixture"

    def __init__(self, table: Dict[str, List[Detection2D]]):
        self.table = table
        self._key = "*"

    def set_key(self, key: str):
        self._key = key

    def segment(self, rgb, concepts):
        dets = self.table.get(self._key, self.table.get("*", []))
        return [d for d in dets if d.concept in concepts]


def box_mask(h, w, x0, y0, x1, y1) -> np.ndarray:
    m = np.zeros((h, w), bool); m[int(y0):int(y1), int(x0):int(x1)] = True; return m
