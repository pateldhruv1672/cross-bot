"""Closed-loop policy rollout inside tools/datagen/multitable.py (Isaac, DGX Spark). Replaces the scripted expert for one table
with a trained policy served by tools/eval/policy_server.py, using the SAME scene build, reset, 120 Hz physics, 15 Hz D435i
recording and episode writer as data collection, so observations match the dataset exactly:
  images  = the recorded rig RGB frames (left_wrist, right_wrist, bird_eye), 480x848 uint8
  state   = [left q1..q7, left gripper, right q1..q7, right gripper]; q in rad, gripper normalized 0 open .. 1 closed
  action  = the same 16 values as joint/gripper TARGETS (dataset action = the recorder's commanded target at each frame)
Each 15 Hz action is linearly interpolated over the 8 physics steps to the next frame (the expert also interpolates its
targets per physics step). Skill sequencer (preregistered, identical for every policy):
  1 place cup under outlet -> 2 press one-cup -> [hold still until the machine stops brewing, then the expert's own
  fill rule (collect.run_make_coffee), max 90 s; the dataset has no brew-wait clip] -> 3 cup to handover spot -> 4 right arm cup to tray.
A skill ENDS when its completion condition (the exporter's own cut condition, privileged sim state used for evaluation
only, never as policy input) has held for 0.5 s AND the commanded action has been still (< 2 mrad / tick) for 1 s, or at
its tick cap (2x the longest training clip). Outcome = condition held at the end. A failed skill ends the chain.
"""
import json, math, os, time
import numpy as np
from multiprocessing.connection import Client
from crossbot.hal.contract import gripper_sim_from_norm

SKILLS = [("pick_cup_and_place_under_outlet", "pick up the cup from the table and place it under the coffee outlet", 800),
          ("press_button", "press the one cup button", 330),
          ("take_cup_from_machine_and_place_on_table", "take the cup out from under the outlet and put it on the handover spot on the table", 1030),
          ("pick_cup_and_place_on_tray", "pick up the cup from the handover spot and place it on the tray", 925)]
CAMS = ["left_wrist", "right_wrist", "bird_eye"]
GRIP_OPEN, REST_MPS, POS_TOL, UPRIGHT, PRESS_M, RELEASED_M, FPS = 0.15, 0.004, 0.025, 15.0, 0.0035, 0.0005, 15
HOLD_T, STILL_T, STILL_RAD, BREW_MAX_T = 8, 15, 0.002, 90 * 15


class _Tap:
    """Wraps ep.w.write_step: keeps the last recorded frame (what the dataset stored) and forwards it unchanged."""
    def __init__(self, ep):
        self.n = 0; self.last = None; inner = ep.w.write_step
        def ws(t_wall, armst, frames, Tc, act, t_sensor, **kw):
            self.last = {"armst": armst, "frames": frames, **kw}; self.n += 1
            return inner(t_wall, armst, frames, Tc, act, t_sensor, **kw)
        ep.w.write_step = ws


def _tilt(q):
    w, x, y, z = q
    return math.degrees(math.acos(max(-1.0, min(1.0, 1 - 2 * (x * x + y * y)))))


class PolicyRun:
    def __init__(self, cfg_path):
        self.cfg = json.load(open(cfg_path)); self.log = []

    def run(self, ep, out_dir=None):
        cfg = self.cfg; key = open(os.path.expanduser(cfg["authkey_file"]), "rb").read().strip()
        conn = Client(("127.0.0.1", int(cfg["port"])), authkey=key); hello = conn.send({"op": "hello"}) or conn.recv()
        if ep.w is None:
            raise RuntimeError("policy rollout needs recording on (observations come from the recorder)")
        tap = _Tap(ep); sc = ep.sc; g = sc["goal"]; tray = sc["fixtures"]["tray"]["pos"]
        spout_xy, hand_xy = g["spout"]["xy"], g["xy"]; ep.acting = "both"
        prev = np.concatenate([ep.tgt["left"][0], [0.0], ep.tgt["right"][0], [0.0]]).astype(float)
        stats = {"policy": hello.get("name"), "skills": [], "latency_ms": [], "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        state = {"pos_prev": None, "max_btn": 0.0}

        def tick(target):
            nonlocal prev
            n0 = tap.n; i = 0; sub = 8
            while tap.n == n0:
                f = min(1.0, (i + 1) / sub); v = prev + (target - prev) * f
                ep.tgt["left"] = (v[0:7].copy(), gripper_sim_from_norm(v[7])); ep.tgt["right"] = (v[8:15].copy(), gripper_sim_from_norm(v[15]))
                ep.step(1); i += 1
            prev = target.copy()

        def obs_msg():
            L = tap.last; a = L["armst"]
            st = a["left"]["q"] + [a["left"]["gripper"]] + a["right"]["q"] + [a["right"]["gripper"]]
            return {"op": "act", "state": st, "images": {f"observation.images.{c}": [np.ascontiguousarray(L["frames"][c]["rgb"][..., :3]).tobytes(), list(L["frames"][c]["rgb"][..., :3].shape)] for c in CAMS}}

        def cond(k):
            L = tap.last; p = np.asarray(L["object_pose"]["pos"], float); q = L["object_pose"]["quat"]
            sp = 0.0 if state["pos_prev"] is None else float(np.linalg.norm(p - state["pos_prev"])) * FPS
            state["pos_prev"] = p; rest = sp < REST_MPS and _tilt(q) < UPRIGHT
            gl, gr = L["armst"]["left"]["gripper"], L["armst"]["right"]["gripper"]; b = L.get("buttons") or {}
            near = lambda xy, t: float(np.linalg.norm(p[:2] - np.asarray(xy[:2], float))) < t
            if k == 0: return gl < GRIP_OPEN and near(spout_xy, POS_TOL) and rest
            if k == 1:
                bt = float(b.get("one_cup", 0.0)); state["max_btn"] = max(state["max_btn"], bt)
                oth = max([v for kk, v in b.items() if kk != "one_cup"] or [0.0])
                return state["max_btn"] >= PRESS_M and bt < RELEASED_M and (L.get("machine") or {}).get("brewing") == "one_cup" and oth < RELEASED_M
            if k == 2: return gl < GRIP_OPEN and near(hand_xy, POS_TOL) and rest
            return gr < GRIP_OPEN and near(tray, 0.25) and rest

        tick(prev)                                   # first recorded frame
        ok_chain = True
        for k, (name, task, cap) in enumerate(SKILLS):
            conn.send({"op": "start", "skill": k + 1, "task": task}); conn.recv()
            ep.phase = f"policy_{name}"; ep.chain_stage = name
            held = still = 0; t = 0; s_t0 = time.time(); held_max = 0
            while t < cap:
                m = obs_msg(); conn.send(m); r = conn.recv()
                if "error" in r: raise RuntimeError(r["error"])
                a_ = np.asarray(r["action"], float); stats["latency_ms"].append(r["ms"])
                still = still + 1 if float(np.max(np.abs(a_ - prev))) < STILL_RAD else 0
                tick(a_); t += 1
                held = held + 1 if cond(k) else 0; held_max = max(held_max, held)
                if held >= HOLD_T and still >= STILL_T:
                    break
            ok = held >= HOLD_T
            stats["skills"].append({"skill": name, "ok": ok, "ticks": t, "cap": cap, "ended_by": "condition+still" if t < cap else "cap",
                                    "held_ticks_at_end": held, "held_max": held_max, "wall_s": round(time.time() - s_t0, 1)})
            if not ok:
                ok_chain = False; break
            if k == 1:                               # brew wait: the scripted expert's exact rule (collect.run_make_coffee)
                import collect as CL
                ep.phase = "wait_brew"; ep.chain_stage = "fill"; w = 0
                while ep.panel.state.brewing and w < BREW_MAX_T:
                    tick(prev); w += 1
                if ep.fill_dynamic and not ep.panel.state.brewing and 0.0 < CL.BREW_TARGET_FRACTION - (ep.fill_fraction or 0.0) <= 0.02 \
                        and not any(b_.get("event") == "cup_not_under_spout" for b_ in ep.brew_log):
                    ep.set_fill(CL.BREW_TARGET_FRACTION); ep.brew_log.append({"event": "brew_end_final_step", "fraction": CL.BREW_TARGET_FRACTION}); tick(prev)
                filled = (not ep.fill_dynamic) or (ep.fill_fraction or 0.0) >= CL.BREW_TARGET_FRACTION - 1e-6
                stats["brew_wait_ticks"] = w; stats["fill_fraction_after_brew"] = ep.fill_fraction
                if ep.panel.state.brewing or not filled:
                    stats["skills"].append({"skill": "wait_brew", "ok": False, "brewing": bool(ep.panel.state.brewing), "fill": ep.fill_fraction}); ok_chain = False; break
        try:
            conn.send({"op": "bye"}); conn.recv(); conn.close()
        except Exception:
            pass
        lat = stats.pop("latency_ms"); stats["latency_ms"] = {"p50": float(np.median(lat)) if lat else None, "p95": float(np.percentile(lat, 95)) if lat else None, "n": len(lat)}
        stats["chain_ok"] = ok_chain; stats["skills_ok"] = sum(s.get("ok", False) for s in stats["skills"] if s["skill"] != "wait_brew")
        fail = None if ok_chain else next((s["skill"] for s in stats["skills"] if not s.get("ok")), None)
        return {"ok": ok_chain, "failure": None if ok_chain else f"policy failed at {fail}", "policy_rollout": stats}
