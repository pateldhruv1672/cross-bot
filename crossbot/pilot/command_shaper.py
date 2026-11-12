"""SIM-ONLY surrogate command shaper for the Go2 (DEFAULT OFF). Coordinator decision 2026-11-12.

Why: the Isaac Lab flat-velocity checkpoint that stands in for the Go2's locomotion in simulation has a deadband: small
commands barely move it (vx 0.05 m/s gave 0.034 m in 6 s; wz -0.14 rad/s gave -0.033 rad/s), while Nav2 near a goal
asks for exactly such commands (live6: vx <= 0.068 m/s). The robot then never arrives. This module raises a SMALL
nonzero command to the measured minimum effective command of the surrogate, per axis and sign, so navigation can be
evaluated in simulation.

Scope (non-negotiable):
  * Simulation surrogate ONLY. The physical Go2 keeps the stock Unitree controller and the shared configs/nav2 stay
    unchanged; this is never applied on the hardware path (the hardware driver has its own documented shaping,
    crossbot/robots/go2/sport_interface.py). Runs that use it are labelled in meta/summary.
  * Default off: nothing is shaped unless the pilot is started with --go2-sim-shaper <config>.
  * Exact zero stays zero; |v| below `zero_eps` counts as zero (stop requests, smoother noise) and is sent as 0.0.
  * Overrides win: a watchdog stop (no /cmd_vel within the gate timeout) or a stale-scan stop (scan_guard not "ok", or
    its state not received recently) outputs (0, 0, 0) whatever the input.
  * Never larger than the measured minimum: a boosted axis is set to exactly min_effective (no extra gain), then the
    Nav2 limits apply. Commands at or above the minimum pass unchanged. Downstream collision checks (the pilot's
    ForwardGuard) see the shaped command, so the larger look-ahead of a boosted command is accounted for.
  * Every tick logs requested / shaped / achieved; the achieved velocity comes from the simulator state.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from typing import Dict, Optional, Tuple

AXES = ("vx", "vy", "wz")


@dataclass(frozen=True)
class ShaperConfig:
    # minimum effective |command| per axis and sign (measured on the surrogate; see configs/pilot/go2_sim_shaper.json)
    min_effective: Dict[str, Dict[str, float]]          # {"vx": {"+": .., "-": ..}, "vy": {...}, "wz": {...}}
    zero_eps: Dict[str, float] = field(default_factory=lambda: {"vx": 0.01, "vy": 0.01, "wz": 0.02})
    limits: Tuple[float, float, float, float] = (-0.30, 0.60, 0.30, 1.0)   # vx min, vx max, |vy|, |wz| (ros_io.LIMITS go2)
    guard_state_max_age_s: float = 1.0                  # scan_guard state older than this (sim s) counts as stale
    source: str = ""                                    # provenance: measurement run(s)
    label: str = "SIM-ONLY surrogate deadband compensation (Isaac Lab Go2 checkpoint); never applied to hardware"

    @staticmethod
    def load(path: str) -> "ShaperConfig":
        d = json.load(open(path, encoding="utf-8"))
        if d.get("scope") != "simulation_surrogate_only":
            raise ValueError(f"{path}: scope must be 'simulation_surrogate_only' (got {d.get('scope')!r})")
        me = d["min_effective"]
        for ax in AXES:
            for s in ("+", "-"):
                v = float(me.get(ax, {}).get(s, 0.0))
                cap = 0.6 if ax == "wz" else 0.3          # a "minimum" above this is not deadband compensation any more
                if not math.isfinite(v) or not (0.0 <= v <= cap):
                    raise ValueError(f"{path}: min_effective {ax}{s} = {v} outside 0..{cap}")
        return ShaperConfig(min_effective={ax: {s: float(me.get(ax, {}).get(s, 0.0)) for s in "+-"} for ax in AXES},
                            zero_eps={**{"vx": 0.01, "vy": 0.01, "wz": 0.02}, **d.get("zero_eps", {})},
                            guard_state_max_age_s=float(d.get("guard_state_max_age_s", 1.0)), source=str(d.get("source", "")),
                            label=str(d.get("label", ShaperConfig.__dataclass_fields__["label"].default)))


class SurrogateCommandShaper:
    def __init__(self, cfg: ShaperConfig):
        self.cfg = cfg
        self.counts = {"ticks": 0, "boosted": {ax: 0 for ax in AXES}, "zeroed_small": {ax: 0 for ax in AXES},
                       "override_watchdog": 0, "override_scan_stale": 0, "passed": 0}

    def shape(self, cmd: Optional[Tuple[float, float, float]], watchdog_stop: bool = False, scan_stale: bool = False):
        """cmd = requested (vx, vy, wz) or None (no valid command). Returns (shaped (vx, vy, wz), info dict)."""
        self.counts["ticks"] += 1
        info = {"requested": None if cmd is None else [float(c) for c in cmd], "boosted": [], "override": None}
        if watchdog_stop or cmd is None:
            self.counts["override_watchdog"] += 1
            info["override"] = "watchdog"
            return (0.0, 0.0, 0.0), info
        if scan_stale:
            self.counts["override_scan_stale"] += 1
            info["override"] = "scan_stale"
            return (0.0, 0.0, 0.0), info
        out = []
        for ax, v in zip(AXES, cmd):
            v = float(v)
            if not math.isfinite(v) or abs(v) < self.cfg.zero_eps[ax]:
                if v != 0.0:
                    self.counts["zeroed_small"][ax] += 1
                out.append(0.0)
                continue
            m = self.cfg.min_effective[ax]["+" if v > 0 else "-"]
            if abs(v) < m:
                out.append(math.copysign(m, v)); info["boosted"].append(ax); self.counts["boosted"][ax] += 1
            else:
                out.append(v)
        lo, hi, vyl, wzl = self.cfg.limits
        out = (min(max(out[0], lo), hi), min(max(out[1], -vyl), vyl), min(max(out[2], -wzl), wzl))
        if not info["boosted"]:
            self.counts["passed"] += 1
        return out, info

    def report(self) -> Dict:
        return {"enabled": True, "label": self.cfg.label, "source": self.cfg.source,
                "min_effective": self.cfg.min_effective, "zero_eps": self.cfg.zero_eps, "counts": self.counts}


def guard_is_stale(guard_state: Optional[dict], t_now: float, max_age_s: float) -> Tuple[bool, str]:
    """scan_guard state (JSON from scan_guard/state) -> stale? Missing or old state is stale (fail closed)."""
    if not guard_state:
        return True, "no scan_guard state received"
    if guard_state.get("state") != "ok":
        return True, f"scan_guard {guard_state.get('state')}: {guard_state.get('reason', '')}"
    t = guard_state.get("t")
    if t is None or t_now - float(t) > max_age_s:
        return True, f"scan_guard state is {t_now - float(t or 0.0):.2f} s old"
    return False, ""


def min_effective_from_trials(trials, achieved_fraction: float = 0.5):
    """Measured trials -> minimum effective command per axis/sign.

    trials: [{"axis": "vx"|"wz", "cmd": float (signed), "achieved": float (signed steady-state mean)}].
    A command magnitude is EFFECTIVE when every trial at it achieved >= achieved_fraction of the command in the
    commanded direction. min_effective = the smallest effective magnitude; if none was effective the axis/sign is
    reported as None (no data-backed value; do not shape it)."""
    out = {}
    for ax in sorted({t["axis"] for t in trials}):
        for sign in ("+", "-"):
            sel = [t for t in trials if t["axis"] == ax and (t["cmd"] > 0) == (sign == "+") and t["cmd"] != 0]
            mags = sorted({round(abs(t["cmd"]), 4) for t in sel})
            eff = None
            per = {}
            for m in mags:
                r = [(t["achieved"] / t["cmd"]) for t in sel if round(abs(t["cmd"]), 4) == m]
                per[m] = {"n": len(r), "ratio_min": round(min(r), 3), "ratio_mean": round(sum(r) / len(r), 3)}
                if eff is None and len(r) >= 2 and min(r) >= achieved_fraction:
                    eff = m
            out.setdefault(ax, {})[sign] = {"min_effective": eff, "per_magnitude": per}
    return out
