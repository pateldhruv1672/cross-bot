"""System identification for the sim-to-real gap in arm motion.

Per joint, fit a first-order response with a pure delay to (commanded, measured) traces:
    y[k+1] = y[k] + (1 - exp(-dt / tau)) * (u[k - d] - y[k])
Run the SAME command sequence on the twin and on the real arm; differences in delay and tau tell how to set the
twin's action delay and drive gains (or the range to randomize them over).
"""
from __future__ import annotations
from typing import Dict
import numpy as np


def fit_first_order_delay(t: np.ndarray, u: np.ndarray, y: np.ndarray, max_delay_s: float = 0.4) -> Dict[str, float]:
    t, u, y = map(lambda a: np.asarray(a, float), (t, u, y))
    dt = float(np.median(np.diff(t))); best = None
    for d in range(0, int(max_delay_s / dt) + 1):
        ud = u[: len(u) - d] if d else u
        yk, yk1 = y[d:-1], y[d + 1:]
        e = ud[: len(yk)] - yk; dy = yk1 - yk
        if np.dot(e, e) < 1e-12:
            continue
        k = float(np.clip(np.dot(dy, e) / np.dot(e, e), 1e-6, 1 - 1e-9))
        rmse = float(np.sqrt(np.mean((dy - k * e) ** 2)))
        if best is None or rmse < best[2]:
            best = (d, k, rmse)
    d, k, rmse = best
    return {"delay_s": d * dt, "tau_s": -dt / np.log(1 - k), "rmse": rmse, "dt": dt}


def compare(sim: Dict[str, float], real: Dict[str, float]) -> Dict[str, float]:
    return {"extra_delay_for_sim_s": real["delay_s"] - sim["delay_s"], "tau_ratio_real_over_sim": real["tau_s"] / sim["tau_s"]}
