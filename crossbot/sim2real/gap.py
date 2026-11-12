"""Measure the sim-to-real gap on recorded episodes (same format on both sides), so randomization ranges and
fixes come from numbers rather than guesses: depth validity and noise, image statistics, timing, image/state skew."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Dict, List
import numpy as np


def depth_stats(depth_mm: np.ndarray, K: Dict[str, float], roi: float = 0.3) -> Dict[str, float]:
    d = depth_mm.astype(np.float64) / 1000.0; h, w = d.shape
    valid = d > 0
    y0, y1, x0, x1 = int(h * (0.5 - roi / 2)), int(h * (0.5 + roi / 2)), int(w * (0.5 - roi / 2)), int(w * (0.5 + roi / 2))
    ys, xs = np.mgrid[y0:y1, x0:x1]; z = d[y0:y1, x0:x1]; m = z > 0
    out = {"valid_fraction": float(valid.mean()), "median_m": float(np.median(d[valid])) if valid.any() else float("nan")}
    if m.sum() > 50:            # plane fit in the centre: residual = depth noise if the centre is a flat surface
        X = (xs[m] - K["cx"]) * z[m] / K["fx"]; Y = (ys[m] - K["cy"]) * z[m] / K["fy"]
        A = np.c_[X, Y, np.ones_like(X)]; coef, *_ = np.linalg.lstsq(A, z[m], rcond=None)
        out["plane_residual_mm"] = float(np.std(z[m] - A @ coef) * 1000)
    return out


def image_stats(rgb: np.ndarray) -> Dict[str, float]:
    g = rgb.astype(np.float64).mean(axis=2)
    lap = g[1:-1, 1:-1] * 4 - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    return {"mean": float(g.mean()), "std": float(g.std()), "sharpness": float(lap.var()),
            **{f"mean_{c}": float(rgb[..., i].mean()) for i, c in enumerate("rgb")}}


def timing_stats(rows: List[dict]) -> Dict[str, float]:
    t = np.array([r.get("t_wall", r.get("wall_time")) for r in rows], float); dt = np.diff(t)
    out = {"rate_hz": float(1 / np.median(dt)), "dt_p95_ms": float(np.percentile(dt, 95) * 1000), "dt_max_ms": float(dt.max() * 1000)}
    skew = [s.get("t_state", 0) - min(r["t_sensor"].values()) for r in rows if r.get("t_sensor") for s in r.get("arms", {}).values() if "t_state" in s]
    if skew:
        out["state_minus_image_ms_p50"] = float(np.median(skew) * 1000); out["state_minus_image_ms_p95"] = float(np.percentile(skew, 95) * 1000)
    return out


def episode_summary(path: str, every: int = 10) -> Dict[str, Dict[str, float]]:
    d = Path(path); meta = json.loads((d / "meta.json").read_text())
    rows = [json.loads(l) for l in (d / "steps.jsonl").read_text().splitlines() if l.strip()]
    frames = sorted((d / "frames").glob("*.npz"))[::every]
    cams = meta.get("cameras") or {c: {"K_color": meta["intrinsics"]["color"]} for c in rows[0]["T_world_cam"]}
    out = {"timing": timing_stats(rows)}
    for c, cm in cams.items():
        ds, im = [], []
        for f in frames:
            z = np.load(f); ds.append(depth_stats(z[f"{c}_aligned_mm"], cm["K_color"])); im.append(image_stats(z[f"{c}_rgb"]))
        out[c] = {**{k: float(np.nanmean([x.get(k, np.nan) for x in ds])) for k in ds[0]}, **{k: float(np.mean([x[k] for x in im])) for k in im[0]}}
    return out


def gap_report(sim_path: str, real_path: str) -> Dict[str, Dict[str, float]]:
    s, r = episode_summary(sim_path), episode_summary(real_path)
    return {k: {m: {"sim": s[k].get(m), "real": r[k].get(m)} for m in set(s[k]) | set(r[k])} for k in set(s) & set(r)}
