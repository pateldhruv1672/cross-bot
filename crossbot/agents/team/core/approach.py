"""People moving toward a robot's standing spot, from person sightings only (own camera sightings, or sightings any robot published).

Used by the Go2 executor (hands a survey / look_around back to the planner between views) and by the Go2 planner prompt (facts
only). Nothing here moves a robot or decides to yield: the planner (Qwen) chooses whether to step aside (e2ediag_6 F6-6,
coordinator decision 2026-11-29: keep go2_dock, add a yield option, no rule-based trigger, safety rules unchanged).
"""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence


def person_tracks(points: Iterable[Dict[str, Any]], max_link_dt: float = 8.0, speed_mps: float = 1.6) -> List[List[Dict[str, Any]]]:
    """Group sightings {"xy": (x, y), "t": sim s} into tracks: each sighting continues the nearest earlier track it could have
    walked from (0 < dt <= max_link_dt, distance <= speed_mps * dt + 0.3 m). Sightings of one frame never link to each other
    (two people seen together are not one person jumping)."""
    tracks: List[List[Dict[str, Any]]] = []
    for s in sorted((p for p in points if p.get("t") is not None and p.get("xy") is not None), key=lambda p: float(p["t"])):
        best, bd = None, None
        for tr in tracks:
            a = tr[-1]
            dt = float(s["t"]) - float(a["t"])
            if dt <= 0 or dt > max_link_dt:
                continue
            d = math.dist(a["xy"][:2], s["xy"][:2])
            if d <= speed_mps * dt + 0.3 and (bd is None or d < bd):
                best, bd = tr, d
        if best is not None:
            best.append(s)
        else:
            tracks.append([s])
    return tracks


def approaching(points: Iterable[Dict[str, Any]], here_xy: Sequence[float], t_now: float, window_s: float = 10.0,
                max_dist_m: float = 3.0, min_closing_mps: float = 0.2, max_age_s: float = 3.0, min_span_s: float = 0.8,
                min_closed_m: float = 0.3, recent_s: float = 2.5) -> List[Dict[str, Any]]:
    """Tracks whose newest sighting is at most max_age_s old, within max_dist_m of here_xy, and whose distance to here_xy
    shrank by at least min_closed_m at min_closing_mps or more over the track's last recent_s (its last two sightings if fewer). A seated or standing person (no walk)
    and a person walking past or away are not approaching. Nearest first:
    [{"xy", "dist_m", "closing_mps", "eta_s", "seen_ago_s", "n"}]."""
    pts = [p for p in points if p.get("t") is not None and float(t_now) - float(p["t"]) <= window_s]
    out = []
    for tr in person_tracks(pts):
        if len(tr) < 2:
            continue
        b = tr[-1]
        recent = [p for p in tr if float(b["t"]) - float(p["t"]) <= recent_s]   # what the person is doing NOW, not over the window
        if len(recent) < 2:
            recent = tr[-2:]
        a = recent[0]
        span = float(b["t"]) - float(a["t"])
        age = float(t_now) - float(b["t"])
        if span < min_span_s or age > max_age_s:
            continue
        d0, d1 = math.dist(a["xy"][:2], here_xy[:2]), math.dist(b["xy"][:2], here_xy[:2])
        closing = (d0 - d1) / span
        if d1 > max_dist_m or closing < min_closing_mps or (d0 - d1) < min_closed_m:
            continue
        out.append({"xy": [round(float(b["xy"][0]), 2), round(float(b["xy"][1]), 2)], "dist_m": round(d1, 2),
                    "closing_mps": round(closing, 2), "eta_s": round(max(0.0, d1 - 0.6) / closing, 1),
                    "seen_ago_s": round(age, 1), "n": len(tr)})
    return sorted(out, key=lambda r: r["dist_m"])


def approach_text(rows: List[Dict[str, Any]]) -> str:
    return "\n".join(f"- a person at ({r['xy'][0]:.2f}, {r['xy'][1]:.2f}), {r['dist_m']:.1f} m from you, coming closer at "
                     f"{r['closing_mps']:.1f} m/s (about {r['eta_s']:.0f} s to 0.6 m if they keep coming), last seen {r['seen_ago_s']:.0f} s ago, "
                     f"{r['n']} sightings" for r in rows[:4]) or "none"
