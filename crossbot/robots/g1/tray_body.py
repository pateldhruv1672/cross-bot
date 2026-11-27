"""G1Body binding over the existing Isaac tray scene (tray_sim.py), for crossbot.robots.g1.cafe_controller.

The binding drives the SAME whole-body code the standalone executor uses (GR00T lower policy, arm IK, Revo2 hands, pick
and place phase machines in tray_sim.control) through a few guarded hooks that are active only when env["ext"] is set:
  settle --(begin_pick)--> approach .. hold --> ext_hold (tray held, standing)        pick
  settle/ext_walk  <- drive(vx, vy, wz, "hold")                                      unloaded walking (navigate_to)
  ext_hold         <- drive(vx, vy, wz, "carry")                                     loaded walking (carry route)
  ext_hold --(begin_place)--> carry (final approach to the counter) .. placed_done   place
Without env["ext"] nothing changes, so standalone runs (with or without the file executor) keep their behaviour.

Scope today: the tray scene that tray_sim.py builds (lab layout: robot at the tray pickup pose, a counter at every
layout delivery). It does NOT build the robot into another stage: setup() raises for a foreign stage until the scene
construction in tray_sim.py is split out (see cafe request blocker G1-B1).
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

POSE_FALLBACK = {"id": "G1-S3", "where": "robot pose (route following, arrival, near facts)",
                 "why": "Isaac pelvis root state used as odometry stand-in"}


class TraySimBody:
    pose_source = "Isaac pelvis root state (odometry stand-in, fallback G1-S3)"
    pose_fallback = POSE_FALLBACK

    def __init__(self, ns: dict, env: dict):
        """ns: tray_sim module globals (npy, pose, lin_vel, quat_xyzw_to_matrix, exe_contacts, exe_dest_contact, PAYLOAD, TRAY);
        env: the robot environment dict tray_sim built (ENV[0])."""
        self.ns, self.e = ns, env
        env["ext"] = True
        env["ext_cmd"] = None
        self._job = None

    # ---------------- G1Body ----------------
    def setup(self, stage, world, lab_frame) -> None:
        if stage is not None and stage is not self.ns.get("stage"):
            raise NotImplementedError("TraySimBody can only drive the robot tray_sim.py built; building the G1 into a foreign "
                                      "café stage needs the scene construction split out of tray_sim.py (blocker G1-B1)")

    def _root(self):
        rt = self.ns["npy"](self.e["art"].get_root_transforms())[0]
        return rt, self.ns["quat_xyzw_to_matrix"](rt[3:7])

    def pose_lab(self) -> Optional[list]:
        rt, R = self._root()
        if not np.all(np.isfinite(rt[:7])):
            return None
        return [round(float(rt[0]), 4), round(float(rt[1]), 4), round(float(rt[2]), 4),
                round(math.degrees(math.atan2(R[1, 0], R[0, 0])), 2)]

    def fallen(self) -> bool:
        return self.e.get("fell_at") is not None or self.e.get("phase") == "dead"

    def drive(self, vx: float, vy: float, wz: float, posture: str) -> None:
        ph = self.e.get("phase")
        if posture == "carry" and ph != "ext_hold":
            raise RuntimeError(f"loaded drive requested in phase {ph}; the tray is not held")
        if posture == "hold" and ph not in ("settle", "ext_walk"):
            raise RuntimeError(f"unloaded drive requested in phase {ph}")
        self.e["ext_cmd"] = (float(vx), float(vy), float(wz))

    def hand_contacts_N(self) -> dict:
        lc = self.e.get("last_contact") or {}
        return {s: round(float(np.linalg.norm(np.asarray(lc.get(s, np.zeros(3)), float))), 2) for s in ("left", "right")}

    def begin_pick(self, target: str) -> None:
        ph = self.e.get("phase")
        self.e["ext_cmd"] = None
        if ph not in ("settle", "ext_walk"):
            self._job = {"kind": "pick", "refused": f"pick needs the untouched tray scene (phase {ph}); this fixture has one tray"}
            return
        self.e["ext_pick"] = True
        self._job = {"kind": "pick"}

    def pick_step(self, sim_t: float) -> Optional[dict]:
        j, e = self._job, self.e
        if j is None or j["kind"] != "pick":
            return None
        perceived = e.get("tray_world_perc") is not None and e.get("grasp_source") in (None, "perceived_odometry")
        fb = [] if perceived else [{"id": "G1-S4", "where": "pick: approach and grasp targets", "why": "tray pose from simulator state (no tray perception)"}]
        if j.get("refused"):
            self._job = None
            return {"ok": False, "reason": j["refused"], "measured": {}, "fallbacks": []}
        bad = ("scene invalid: " + str(e.get("scene_invalid"))) if e.get("invalid_done") else \
              ("grasp check refused the lift: " + str((e.get("grasp_check") or {}).get("reasons"))) if e.get("refused_done") else \
              (f"robot fell at t={e.get('fell_at')}") if self.fallen() else None
        if bad:
            self._job = None
            return {"ok": False, "reason": bad, "measured": {"grasp_check": e.get("grasp_check")}, "fallbacks": fb}
        if e.get("phase") != "ext_hold":
            return None
        self._job = None
        if "privileged" in str((e.get("lift_trim") or {}).get("source", "privileged (no own-sensor trim)")):
            fb.append({"id": "G1-S2", "where": "pick: lift trim", "why": "tray clearance above the counter from simulator state"})
        return {"ok": True, "reason": None, "fallbacks": fb,
                "measured": {"grasp_check": e.get("grasp_check"), "lift_trim": e.get("lift_trim"), **self._truth()}}

    def begin_place(self, table: dict) -> None:
        e = self.e
        self.e["ext_cmd"] = None
        if e.get("phase") != "ext_hold" or table["table"] not in (e.get("dests") or {}):
            self._job = {"kind": "place", "refused": f"place needs the held tray and a counter for {table['table']} (phase {e.get('phase')})"}
            return
        e["ext_place"] = table["table"]
        self._job = {"kind": "place", "table": table["table"], "t_done": None}

    def place_step(self, sim_t: float) -> Optional[dict]:
        j, e, ns = self._job, self.e, self.ns
        if j is None or j["kind"] != "place":
            return None
        fb = [{"id": "G1-S1", "where": "place: final approach and lowering", "why": "destination counter pose from the authored scene, tray-in-torso from simulator state"}]
        if j.get("refused"):
            self._job = None
            return {"ok": False, "reason": j["refused"], "measured": {}, "fallbacks": []}
        if self.fallen():
            self._job = None
            return {"ok": False, "reason": f"robot fell at t={e.get('fell_at')}", "measured": {}, "fallbacks": fb}
        if e.get("phase") != "placed_done":
            return None
        if j["t_done"] is None:
            j["t_done"] = sim_t
        if sim_t - j["t_done"] < 1.0:                # one more second at rest before measuring (as the standalone executor)
            return None
        hands, net = ns["exe_contacts"](e)
        dc = ns["exe_dest_contact"](e)
        if dc["tray_dest_contact_points"] == 0 and sim_t - j["t_done"] < 1.5:
            return None
        self._job = None
        blocked = e.get("phase_final")
        T_est = e.get("exe_fk_tray_w")
        meas = {"hand_N": {k: np.asarray(v, float).tolist() for k, v in hands.items()}, "net_N": np.asarray(net, float).tolist(),
                "support_contact_N": dc["tray_dest_force_N"] if dc["tray_dest_contact_points"] > 0 else None,
                "support_contact_points": dc["tray_dest_contact_points"], "tray_mass": float(ns["PAYLOAD"]),
                "tray_lab": None if T_est is None else [round(float(v), 4) for v in T_est[:3, 3]],
                "tray_position_source": "hand-FK of measured arm joints before release, composed with the torso pose (sim link state)",
                "tray_speed": self._truth()["truth_tray_speed_mps"], "tray_speed_source": "simulator tray velocity (truth stand-in for a settle check)",
                "release": {"blocked": e.get("retreat_blocked"), "stopped": e.get("retreat_stopped"), "phase_final": blocked},
                "place_arrive_err": e.get("place_arrive_err"), **self._truth()}
        fb.append({"id": "G1-S5", "where": "place: tray at rest check", "why": "tray speed read from simulator state"})
        why = None if not blocked else "release did not complete: " + str(e.get("retreat_blocked") or e.get("retreat_stopped"))
        return {"ok": not blocked, "reason": why, "measured": meas, "fallbacks": fb}

    def cameras(self) -> list:
        return [c["path"] for c in (self.ns.get("EXECAMS") or {}).values()]

    def stop(self) -> None:
        self.e["ext_cmd"] = (0.0, 0.0, 0.0)

    # ---------------- helpers ----------------
    def _truth(self) -> dict:
        """Scoring-only truth (never used for decisions)."""
        ns, e = self.ns, self.e
        T = ns["pose"](e["tray_v"])
        up = T[:3, 2]
        cups = [np.linalg.inv(T) @ ns["pose"](v) for v in e["cup_v"]]
        return {"truth_tray_lab": [round(float(v), 4) for v in T[:3, 3]],
                "truth_tray_tilt_deg": round(float(np.degrees(np.arccos(np.clip(up[2], -1, 1)))), 2),
                "truth_tray_speed_mps": round(float(np.linalg.norm(ns["lin_vel"](e["tray_v"]))), 4),
                "truth_cups_upright": int(sum(float(np.degrees(np.arccos(np.clip(c[2, 2], -1, 1)))) < 20 for c in cups)),
                "truth_cups_total": len(cups)}
