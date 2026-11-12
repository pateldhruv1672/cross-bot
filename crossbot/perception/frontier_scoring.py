"""VLM-guided frontier scoring from the robot's own camera keyframes (Go2 exploration, no prior map).

Perception does NOT pick goals or extract frontiers: the exploration executor (integration) sends frontier candidates
from the online SLAM map; this module returns a semantic score per frontier from what the camera actually saw.

For each frontier (world x, y) it finds the newest stored keyframe whose view contains the frontier point (projected
at `probe_height_m`, in front of the camera, inside the image, within `max_range_m`). Frontiers sharing a keyframe are
drawn as numbered markers on that image and the VLM (Qwen3.5 on the Spark) is asked, once per keyframe, how likely
moving toward each marker reveals the env pack's exploration targets (people, tables, seats, unexplored rooms) and
whether the marker is blocked (wall, furniture). Bounded latency: one call per keyframe, at most `max_calls`, each
with `timeout_s`; a frontier without a view gets source "no_view", a failed or late call "timeout"/"error", always
with vlm=None so the executor falls back to its geometric score. Never uses the authored layout."""
from __future__ import annotations

import math
import os
import tempfile
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutTimeout
from dataclasses import dataclass, field
from typing import Tuple, Any, Deque, Dict, List, Optional, Sequence

import numpy as np

SCHEMA = "crossbot-perception/frontier-scores-v1"


@dataclass
class Keyframe:
    stamp: float
    rgb: np.ndarray                 # HxWx3 uint8 (RGB)
    T_world_optical: np.ndarray     # 4x4, optical +z forward
    fx: float
    fy: float
    cx: float
    cy: float
    robot: str = ""
    sensor: str = ""


@dataclass
class FrontierScoringConfig:
    targets: Sequence[str] = ("person", "table", "chair")
    robots: Tuple[str, ...] = ()       # robots whose OWN keyframes may be used (empty = any); the Go2 agent scores with Go2 frames only
    environment: str = "an indoor room"
    probe_heights_m: Sequence[float] = (0.15, 0.5)   # frontier = floor boundary; try near-floor first, then 0.5 m
    max_range_m: float = 8.0
    margin_px: int = 12
    keep_keyframes: int = 40
    max_keyframe_age_s: float = 60.0
    max_calls: int = 2
    timeout_s: float = 8.0          # measured Qwen3.5-35B-A3B on the shared Spark: 5.6-6.2 s per call (512 px, 5 markers)
    image_width: int = 512


def _unit(v) -> float:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return 0.0
    return min(1.0, max(0.0, v)) if math.isfinite(v) else 0.0


def project(kf: Keyframe, xyz) -> Optional[tuple]:
    """World point -> (u, v, depth) in the keyframe image, or None if behind / outside."""
    T = np.asarray(kf.T_world_optical, float)
    p = T[:3, :3].T @ (np.asarray(xyz, float) - T[:3, 3])
    if p[2] <= 0.05:
        return None
    u = kf.fx * p[0] / p[2] + kf.cx; v = kf.fy * p[1] / p[2] + kf.cy
    return float(u), float(v), float(p[2])


class FrontierScorer:
    def __init__(self, vlm, cfg: Optional[FrontierScoringConfig] = None, clock=time.time):
        self.vlm, self.cfg, self.clock = vlm, cfg or FrontierScoringConfig(), clock
        self.kfs: Deque[Keyframe] = deque(maxlen=self.cfg.keep_keyframes)
        self.pool = ThreadPoolExecutor(max_workers=max(1, self.cfg.max_calls))
        self.stats = {"requests": 0, "vlm_calls": 0, "timeouts": 0, "errors": 0}

    def add_keyframe(self, kf: Keyframe):
        if self.cfg.robots and kf.robot not in self.cfg.robots:
            self.stats["foreign_keyframes"] = self.stats.get("foreign_keyframes", 0) + 1
            return
        self.kfs.append(kf)

    def add_frame(self, frame):
        """Convenience for perception RGBDFrame objects (live service keyframes)."""
        K = frame.intrinsics
        self.add_keyframe(Keyframe(float(frame.stamp_s), frame.rgb, np.asarray(frame.T_map_optical, float), K.fx, K.fy, K.cx, K.cy,
                                   frame.robot_id, frame.sensor_id))

    def _view_for(self, xy, now_stamp: Optional[float]):
        for kf in reversed(self.kfs):
            if now_stamp is not None and now_stamp - kf.stamp > self.cfg.max_keyframe_age_s:
                break
            H, W = kf.rgb.shape[:2]
            m = self.cfg.margin_px
            for z in self.cfg.probe_heights_m:
                pr = project(kf, (xy[0], xy[1], z))
                if pr is None:
                    continue
                u, v, d = pr
                if m <= u < W - m and m <= v < H - m and d <= self.cfg.max_range_m:
                    return kf, (u, v, d)
        return None, None

    def _prompt(self, n: int) -> str:
        t = ", ".join(self.cfg.targets)
        return (f"You are guiding a small quadruped robot that is exploring {self.cfg.environment} with no prior map. "
                f"The image is from its front camera. Numbered red markers 1..{n} show candidate directions toward the edge "
                "of the explored area (each marker is drawn on or just above the floor at that place). "
                f"For each marker estimate how likely driving toward it will reveal: {t}, or open unexplored space where such "
                "things could be. Score 0 (wall, dead end, nothing new) to 1 (very likely). Mark blocked=true only if the "
                "marker sits on a wall, closed door or solid furniture the robot cannot pass, and give blocked_confidence 0..1. "
                "Use only what is visible. "
                'Reply JSON only: {"markers": [{"id": 1, "score": 0.0, "blocked": false, "blocked_confidence": 0.0, "reason": "short"}]}')

    def _draw(self, kf: Keyframe, pts: List[tuple]) -> str:
        import cv2
        img = kf.rgb[..., ::-1].copy()
        H, W = img.shape[:2]
        s = self.cfg.image_width / W
        img = cv2.resize(img, (self.cfg.image_width, int(H * s)))
        for i, (u, v) in enumerate(pts, 1):
            c = (int(u * s), int(v * s))
            cv2.circle(img, c, 11, (0, 0, 255), -1); cv2.circle(img, c, 11, (255, 255, 255), 2)
            cv2.putText(img, str(i), (c[0] - 6 if i < 10 else c[0] - 10, c[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        fd, path = tempfile.mkstemp(suffix=".png", prefix="frontier_"); os.close(fd)
        cv2.imwrite(path, img)
        return path

    def score(self, frontiers: Sequence[Dict[str, Any]], request_stamp: Optional[float] = None,
              keep_images: Optional[str] = None) -> Dict[str, Any]:
        """frontiers: [{"key", "x", "y", ...}] in the keyframes' world frame. request_stamp and keyframe stamps are on the
        same (ROS/sim) clock; ages and the keyframe TTL use it. Wall time is used only for the VLM timeout."""
        t0 = self.clock(); self.stats["requests"] += 1
        scores: Dict[str, Dict[str, Any]] = {}
        groups: Dict[int, Dict[str, Any]] = {}
        for f in frontiers:
            kf, pr = self._view_for((f["x"], f["y"]), request_stamp)
            if kf is None:
                scores[f["key"]] = {"vlm": None, "blocked": False, "blocked_confidence": 0.0, "source": "no_view", "keyframe_stamp": None, "reason": "not in any recent view"}
                continue
            g = groups.setdefault(id(kf), {"kf": kf, "items": []})
            g["items"].append((f["key"], pr))
        ordered = sorted(groups.values(), key=lambda g: -len(g["items"]))
        jobs = []
        for g in ordered[: self.cfg.max_calls]:
            path = self._draw(g["kf"], [(u, v) for _, (u, v, d) in g["items"]])
            jobs.append((g, path, self.pool.submit(self.vlm.json, self._prompt(len(g["items"])), [path], "frontier_scores")))
        for g in ordered[self.cfg.max_calls:]:
            for key, _ in g["items"]:
                scores[key] = {"vlm": None, "blocked": False, "blocked_confidence": 0.0, "source": "budget", "keyframe_stamp": g["kf"].stamp, "reason": "over max_calls"}
        deadline = t0 + self.cfg.timeout_s
        images = []
        for g, path, fut in jobs:
            self.stats["vlm_calls"] += 1
            try:
                out = fut.result(timeout=max(0.0, deadline - self.clock()))
                by = {int(m.get("id", -1)): m for m in (out.get("markers") or []) if isinstance(m, dict)}
                for i, (key, (u, v, d)) in enumerate(g["items"], 1):
                    m = by.get(i)
                    if m is None:
                        scores[key] = {"vlm": None, "blocked": False, "blocked_confidence": 0.0, "source": "error", "keyframe_stamp": g["kf"].stamp, "reason": "marker missing in reply"}
                        continue
                    sc = _unit(m.get("score", 0.0)); bc = _unit(m.get("blocked_confidence", 0.0))
                    scores[key] = {"vlm": round(sc, 3), "blocked": bool(m.get("blocked", False)), "blocked_confidence": round(bc, 3), "source": "vlm",
                                   "keyframe_stamp": g["kf"].stamp, "range_m": round(d, 2), "reason": str(m.get("reason", ""))[:160]}
            except FutTimeout:
                self.stats["timeouts"] += 1
                for key, _ in g["items"]:
                    scores[key] = {"vlm": None, "blocked": False, "blocked_confidence": 0.0, "source": "timeout", "keyframe_stamp": g["kf"].stamp, "reason": f"> {self.cfg.timeout_s} s"}
            except Exception as e:
                self.stats["errors"] += 1
                for key, _ in g["items"]:
                    scores[key] = {"vlm": None, "blocked": False, "blocked_confidence": 0.0, "source": "error", "keyframe_stamp": g["kf"].stamp, "reason": f"{type(e).__name__}: {e}"[:160]}
            if keep_images:
                os.makedirs(keep_images, exist_ok=True)
                dst = os.path.join(keep_images, f"kf_{g['kf'].stamp:09.3f}.png"); os.replace(path, dst); images.append(dst)
            else:
                try:
                    os.remove(path)
                except OSError:
                    pass
        for k, v in scores.items():
            if v.get("keyframe_stamp") is not None and request_stamp is not None:
                v["age_s"] = round(request_stamp - v["keyframe_stamp"], 3)
        return {"schema": SCHEMA, "robot_id": ",".join(self.cfg.robots) or None, "request_stamp": request_stamp, "latency_s": round(self.clock() - t0, 3), "scores": scores,
                "images": images, "model": getattr(self.vlm, "model", type(self.vlm).__name__)}


def combine(geometric: float, entry: Optional[Dict[str, Any]], max_age_s: float = 10.0, min_blocked_confidence: float = 0.8) -> Optional[float]:
    """Reference combination for executors: geometric (e.g. size / (1 + distance)) scaled by (0.5 + vlm) when a fresh
    VLM score exists. None = drop, only when blocked AND blocked_confidence >= min_blocked_confidence (never from the
    bool alone). no_view / timeout / error / stale: the geometric score unchanged."""
    if not entry or entry.get("source") != "vlm" or entry.get("vlm") is None:
        return geometric
    if entry.get("age_s") is not None and entry["age_s"] > max_age_s:
        return geometric
    if entry.get("blocked") and float(entry.get("blocked_confidence") or 0.0) >= min_blocked_confidence:
        return None
    return geometric * (0.5 + float(entry["vlm"]))
