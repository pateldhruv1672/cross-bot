"""xArm station serve policy (pure Python + numpy; no Isaac): the decisions of the press and of a place on the station table.

Dhruv 2026-11-29 (cross-bot/state/parallelRun/autonomousCafeAcceptance/brewPolicy, mode verified_press_assumed_fill):
  * the press must be VERIFIED from the robot's own sensing (fingertip travel from kinematics + push force from joint efforts);
    a planned command or simulator state never counts, missing evidence does not pass, a failed or unverified press emits nothing;
  * after a verified press with the cup measured standing in the machine slot, the machine's normal cycle is allowed to finish
    and the fill is then ASSUMED (a disclosed assumption, predicate ``assumed_contents``), never measured: no liquid-level check,
    no fill threshold, and no second press because the fill cannot be seen (the brewed cup is never pressed again);
  * the cup is then picked from the spout and placed on a perceived support: the station table by default (a free spot chosen
    from the bird-eye obstacles and the remembered fixtures), the tray only when the task asks for it (G1 handoff).
Grasp, release and placement verification are unchanged (finger encoders, re-perception, measured support).
"""
from __future__ import annotations
import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

ASSUMED_FILL_PROFILE = "verified-press-assumed-fill"
# profiles in which the station records brewed_with(machine, cup) from a verified press while the cup is measured in the slot
BREW_FACT_PROFILES = ("sim-fill-unverified", ASSUMED_FILL_PROFILE)
ASSUMED_PREDICATE = "assumed_contents"
ASSUMED_CONTENT = "coffee"


def press_verdict(travel_m: Optional[float], axial_short_m: Optional[float], force_n: Optional[float], *, travel_min_m: float,
                  short_min_m: float, force_min_n: float, base_reads: bool = False) -> Dict:
    """Was the button actually pressed, from robot-side sensing only.
    travel: fingertip travel past the cap face (kinematics); axial_short: how far the stiff arm stopped short of the commanded
    push (pushed back by the button spring); force: push force along the button normal from joint efforts.
    Contact needs a joint-effort reading; only the simulator-read baseline (base_reads) may judge contact from the push-back
    alone, and that use is returned as fallback XP1. Returns pressed / travel_ok / force_ok / why / fallback."""
    travel_ok = travel_m is not None and travel_m >= travel_min_m
    short_ok = axial_short_m is not None and axial_short_m >= short_min_m
    fallback = None; effort_required = None
    if force_n is None and not base_reads:
        force_ok = False
        effort_required = "no joint-effort reading: press not verified"
    elif force_n is None:
        force_ok = short_ok
        fallback = "no joint-effort reading: contact judged from the arm being pushed back (kinematics) only"
    else:
        force_ok = force_n >= force_min_n or short_ok
    pressed = bool(travel_ok and force_ok and travel_m is not None)
    why = None
    if not pressed:
        why = "press not sensed: travel %s mm (min %.1f), force %s N (min %.1f)" % (
            None if travel_m is None else round(travel_m * 1e3, 2), travel_min_m * 1e3, force_n, force_min_n)
    return {"pressed": pressed, "travel_ok": travel_ok, "force_ok": force_ok, "short_ok": short_ok, "why": why,
            "fallback": fallback, "effort_required": effort_required}


def assumed_fill_fact(profile: str, *, cup: str, brewed_with_emitted: bool, button: str, cycle_s: Optional[float],
                      waited_s: float, press_evidence: str) -> Tuple[Optional[Dict], Dict]:
    """The disclosed fill assumption after a verified press (profile verified-press-assumed-fill only).
    Written only when the station also recorded brewed_with (verified press while the cup was measured in the slot) and it
    waited at least the machine's specified cycle for that button. Never a measurement: assumed=True, measured=False."""
    rec = {"profile": profile, "assumed": False}
    if profile != ASSUMED_FILL_PROFILE:
        rec["why"] = "profile %s does not assume fill" % profile; return None, rec
    if not brewed_with_emitted:
        rec["why"] = "no brew recorded (press not verified or the cup was not measured in the slot): nothing assumed"; return None, rec
    if cycle_s is None:
        rec["why"] = "machine cycle length for button %s is not declared: fill not assumed" % button; return None, rec
    if waited_s + 1e-6 < cycle_s:
        rec["why"] = "waited %.2f s, machine cycle is %.2f s: fill not assumed" % (waited_s, cycle_s); return None, rec
    src = ("ASSUMED, not measured (profile %s, Dhruv 2026-11-29 brewPolicy): the machine's normal %s cycle (%.1f s, declared "
           "machine spec) completed after a verified press (%s) with the cup measured standing in the slot; no liquid-level "
           "check was made" % (profile, button, cycle_s, press_evidence))
    rec.update(assumed=True, cycle_s=round(float(cycle_s), 3), waited_s=round(float(waited_s), 3))
    return {"s": cup, "p": ASSUMED_PREDICATE, "o": ASSUMED_CONTENT, "assumed": True, "measured": False, "button": button,
            "basis": "verified_press+machine_cycle", "source": src}, rec


class BrewLedger:
    """Cups this station has brewed in the run (a verified press with the cup measured in the slot). A brewed cup is never
    pressed again (a second cycle would overflow it; the fill being invisible is not a reason to press), and under the
    assumed-fill profile its camera fill readings are not published as facts (the simulated cup holds no liquid, so a
    reading would contradict the disclosed assumption; it stays in the result's measurements)."""

    def __init__(self):
        self.brewed: Dict[str, Dict] = {}

    def record(self, cup: str, **info):
        self.brewed[cup] = dict(info)

    def is_brewed(self, cup: str) -> bool:
        return cup in self.brewed

    def press_refusal(self, cup_in_slot: Optional[str]) -> Optional[str]:
        if cup_in_slot is not None and cup_in_slot in self.brewed:
            b = self.brewed[cup_in_slot]
            return ("%s in the machine slot was already brewed (verified press of %s at sim %.1f s): it is not pressed again; "
                    "pick it from the spout" % (cup_in_slot, b.get("button"), float(b.get("sim_t") or 0.0)))
        return None

    def withhold_fill(self, profile: str, cup: str) -> bool:
        return profile == ASSUMED_FILL_PROFILE and self.is_brewed(cup)


def _box_hits_disc(box: Dict, xy: Sequence[float], r: float, z_lo: float, z_hi: float) -> bool:
    """A cup footprint (disc of radius r at xy, standing from z_lo to z_hi) against an obstacle box {pos, dims, quat wxyz (yaw)}."""
    px, py, pz = (float(v) for v in box["pos"]); dx, dy, dz = (float(v) for v in box["dims"])
    if pz + dz / 2 <= z_lo or pz - dz / 2 >= z_hi:
        return False
    q = box.get("quat") or [1.0, 0.0, 0.0, 0.0]
    yaw = math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
    c, s = math.cos(yaw), math.sin(yaw); vx, vy = float(xy[0]) - px, float(xy[1]) - py
    lx, ly = c * vx + s * vy, -s * vx + c * vy                     # point in the box frame
    ex, ey = max(abs(lx) - dx / 2, 0.0), max(abs(ly) - dy / 2, 0.0)
    return math.hypot(ex, ey) < r


def free_table_spot(*, table_size: Sequence[float], top: float, arm_bases: Dict[str, Sequence[float]], reach_m: float,
                    boxes: Iterable[Dict], cup_r: float, cup_h: float, must_reach: Sequence[Sequence[float]] = (),
                    avoid_discs: Iterable[Tuple[float, float, float]] = (), prefer_xy: Optional[Sequence[float]] = None,
                    clearance: float = 0.03, edge_margin: float = 0.06, base_clear: float = 0.20, reach_margin: float = 0.05,
                    grid: float = 0.02, reach_all: bool = False) -> Tuple[Optional[List[float]], Dict]:
    """A free spot on the station table for the cup: inside the table top (edge margin), clear of every obstacle box (perceived
    bird-eye columns, the machine parts, the tray floor and rims) and of the avoid discs (other supports such as the handover
    coaster, so the measured support is the table) by the cup radius + clearance, at least base_clear from each arm base and
    within reach (minus a margin) of an arm that also reaches every must_reach point. Nearest to prefer_xy (the cup's own
    earlier table spot when known), else nearest to the middle of the reachable arms' work area. reach_all: the spot must also
    be within reach of EVERY arm in arm_bases (a spot one arm can hand to the other). Returns (xy | None, diag)."""
    L, W = float(table_size[0]), float(table_size[1]); r = cup_r + clearance
    z_lo, z_hi = top + 0.002, top + cup_h
    bx = [b for b in boxes if b.get("name") != "table"]
    discs = [tuple(float(v) for v in d) for d in avoid_discs]
    arms = {s: np.asarray(b[:2], float) for s, b in arm_bases.items()}
    ok_arms = [s for s, b in arms.items() if all(np.linalg.norm(np.asarray(p[:2], float) - b) <= reach_m - reach_margin for p in must_reach)]
    diag = {"arms": ok_arms, "n_boxes": len(bx), "n_discs": len(discs), "clearance_m": clearance, "cup_r_m": round(cup_r, 4)}
    if not ok_arms:
        diag["why"] = "no arm reaches %s within %.2f m" % ([list(p[:2]) for p in must_reach], reach_m - reach_margin); return None, diag
    if prefer_xy is None:
        prefer_xy = np.mean([arms[s] for s in ok_arms], axis=0) + np.array([0.0, -0.35])
    pref = np.asarray(prefer_xy[:2], float)
    xs = np.arange(-L / 2 + edge_margin, L / 2 - edge_margin + 1e-9, grid)
    ys = np.arange(-W / 2 + edge_margin, W / 2 - edge_margin + 1e-9, grid)
    cand = sorted(((float(x), float(y)) for x in xs for y in ys), key=lambda p: (p[0] - pref[0]) ** 2 + (p[1] - pref[1]) ** 2)
    rej = {"reach": 0, "shared": 0, "arm_base": 0, "box": 0, "disc": 0}
    for p in cand:
        d_arm = {s: float(np.linalg.norm(np.asarray(p) - arms[s])) for s in arms}
        if min(d_arm.values()) < base_clear:
            rej["arm_base"] += 1; continue
        if not any(d_arm[s] <= reach_m - reach_margin for s in ok_arms):
            rej["reach"] += 1; continue
        if reach_all and not all(d_arm[s] <= reach_m - reach_margin for s in arms):
            rej["shared"] += 1; continue
        if any(math.hypot(p[0] - dx, p[1] - dy) < rd + r for dx, dy, rd in discs):
            rej["disc"] += 1; continue
        hit = next((b.get("name") for b in bx if _box_hits_disc(b, p, r, z_lo, z_hi)), None)
        if hit is not None:
            rej["box"] += 1; continue
        diag.update(rejected=rej, prefer_xy=[round(float(v), 4) for v in pref], spot_from_prefer_m=round(math.hypot(p[0] - pref[0], p[1] - pref[1]), 3),
                    arm_dist_m={s: round(v, 3) for s, v in d_arm.items()}, reach_all=reach_all,
                    arms_reaching=sorted(s for s in arms if d_arm[s] <= reach_m - reach_margin))
        return [round(p[0], 4), round(p[1], 4)], diag
    diag.update(rejected=rej, why="no free table spot (cup radius + %.0f mm clearance)%s" % (clearance * 1e3, " inside every arm's reach" if reach_all else "")); return None, diag
