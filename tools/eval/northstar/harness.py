"""North Star style harness for the coffee serving chain (protocol: docs/eval/PROTOCOL_coffee_northstar.md).

Runs INSIDE tools/datagen/multitable.py (option --harness-config). Each table of the plan has a role:
  real         the evaluated episode: the harness picks one component per stage from the capability cards, checks the
               stage's completion rule from simulator truth (evaluation only), logs every decision, and may try one
               recovery (cuRobo home, then retry) after a failed stage.
  imagination  lookahead tables (condition C5, privileged oracle tier): idle until the real table posts a request, then
               seeded from the real table's simulator state (arm joints, grippers, object poses, fill, machine state),
               they roll out one candidate each and report the outcome. The real table is never edited; it holds its
               commanded pose while it waits, and that waiting time is charged to its episode.
Components are the scripted expert stages of tools/datagen/collect.py (privileged object poses, stated on their cards)
and, when enabled and present, learned skills served by tools/eval/policy_server.py.
"""
import base64, copy, io, json, math, os, threading, time, traceback
from pathlib import Path
import numpy as np
import collect as CL
import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # tools/eval (policy_client)
from crossbot.hal.contract import gripper_norm_from_sim

STAGES = [("S1", "to_spout"), ("S2", "press_one_cup"), ("S3", "to_handover"), ("S4", "to_tray")]
GRIP_OPEN, REST_MPS, POS_TOL, UPRIGHT, RELEASED_M = 0.15, 0.004, 0.025, 15.0, 0.0005
TRAY_TOL = 0.25
LOOK = {"req": None, "results": {}, "done": False, "slots": [], "seq": 0}


def _tilt(q):
    w, x, y, z = q
    return math.degrees(math.acos(max(-1.0, min(1.0, 1 - 2 * (x * x + y * y)))))


def _jsonable(v):
    return json.loads(json.dumps(v, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


class StageCheck:
    """Completion rules of docs/eval/PROTOCOL_coffee_northstar.md section 1 (same thresholds as policy_client.cond),
    evaluated once after the component returns: cup speed is measured over one 15 Hz frame of holding."""
    @staticmethod
    def measure(ep):
        p0 = np.asarray(CL.T.body_pose(ep.obj_path)["pos"], float)
        ep.step(CL.SUB)
        pz = CL.T.body_pose(ep.obj_path); p1 = np.asarray(pz["pos"], float)
        grip = {}
        for s, c in ep.ctl.items():
            qq = c.q(); grip[s] = float(gripper_norm_from_sim(float(qq[c.grip_idx[0]])))
        speed = float(np.linalg.norm(p1 - p0)) * CL.REC_HZ
        return {"cup_pos": [round(float(v), 4) for v in p1], "tilt_deg": round(_tilt(pz["quat"]), 2), "speed_mps": round(speed, 4),
                "grip": {s: round(g, 3) for s, g in grip.items()}, "buttons": {b: round(v, 5) for b, v in CL.T.button_travel().items()},
                "machine": ep.panel.state.snapshot()}

    @staticmethod
    def ok(stage, m, ep, a_arm, b_arm):
        g = ep.sc["goal"]; rest = m["speed_mps"] < REST_MPS and m["tilt_deg"] < UPRIGHT; p = np.asarray(m["cup_pos"][:2])
        if stage == "S1":
            return m["grip"][a_arm] < GRIP_OPEN and float(np.linalg.norm(p - np.asarray(g["spout"]["xy"][:2]))) < POS_TOL and rest
        if stage == "S2":
            return m["machine"].get("brewing") == "one_cup" and max(m["buttons"].values() or [0.0]) < RELEASED_M
        if stage == "S3":
            return m["grip"][a_arm] < GRIP_OPEN and float(np.linalg.norm(p - np.asarray(g["xy"][:2]))) < POS_TOL and rest
        if stage == "S4":
            t = ep.sc["fixtures"]["tray"]["pos"]
            return m["grip"][b_arm] < GRIP_OPEN and float(np.linalg.norm(p - np.asarray(t[:2]))) < TRAY_TOL and rest
        raise ValueError(stage)


# ------------------------------------------------------------------------------------------------ components
def _expert_stage(stage, ep, a_arm, b_arm, params):
    sc = ep.sc; g = sc["goal"]; o0 = sc["objects"][0]
    if stage == "S1":
        ep.chain_stage = "to_spout"
        return CL.run_to_spout(ep, o=o0, goal={"type": "place", "xy": g["spout"]["xy"], "z_base": g["spout"]["z_base"], "arm": a_arm}, side=a_arm)
    if stage == "S2":
        ep.chain_stage = "press"
        return CL.run_press(ep, button="one_cup", expect={"brewing": "one_cup"}, side=a_arm)
    if stage == "S3":
        ep.chain_stage = "to_handover"; d = np.asarray(params.get("handover_offset_xy", [0.0, 0.0]), float)
        xy = (np.asarray(g["xy"][:2], float) + d).tolist()
        return CL.run_from_spout(ep, o=CL._obj_now(ep, o0), goal={"type": "place", "xy": xy, "z_base": g["z_base"]}, side=a_arm)
    if stage == "S4":
        if CL._fx("clear_arm_a"):
            CL._clear_arm(ep, a_arm, o0)
        t = sc["fixtures"]["tray"]; ep.chain_stage = "to_tray"
        tray_goal = {"type": "place", "xy": [float(t["pos"][0]), float(t["pos"][1])], "z_base": float(t["pos"][2]) + CL.randomize.TRAY_BASE_M, "arm": b_arm}
        return CL.run_side_place(ep, CL._obj_now(ep, o0), tray_goal, b_arm, lidded=False)
    raise ValueError(stage)


def _home(ep, side):
    """cuRobo primitive: collision-checked plan of one (empty) arm to its home TCP pose (collect._clear_arm)."""
    return CL._clear_arm(ep, side, ep.sc["objects"][0])


def brew_wait(ep):
    """The scripted expert's brew rule (collect.run_make_coffee), unchanged."""
    ep.phase = "wait_brew"; ep.chain_stage = "fill"; n = 0
    while ep.panel.state.brewing and n < int(40 * CL.PHYS_HZ):
        ep.step(CL.SUB); n += CL.SUB
    if ep.fill_dynamic and not ep.panel.state.brewing and 0.0 < CL.BREW_TARGET_FRACTION - (ep.fill_fraction or 0.0) <= 0.02 \
            and not any(b_.get("event") == "cup_not_under_spout" for b_ in ep.brew_log):
        ep.set_fill(CL.BREW_TARGET_FRACTION); ep.brew_log.append({"fraction": CL.BREW_TARGET_FRACTION, "event": "brew_end_final_step"}); ep.step(CL.SUB)
    filled = (not ep.fill_dynamic) or (ep.fill_fraction or 0.0) >= CL.BREW_TARGET_FRACTION - 1e-6
    return {"ok": (not ep.panel.state.brewing) and filled, "waited_sim_s": round(n / CL.PHYS_HZ, 2), "fill_fraction": ep.fill_fraction}


def run_component(comp, stage, ep, a_arm, b_arm, params=None):
    params = params or {}; t0 = time.time(); k0 = ep.k
    try:
        if comp.startswith("expert."):
            r = _expert_stage(stage, ep, a_arm, b_arm, params)
        elif comp in (params.get("_servers") or {}):
            r = _policy_stage(stage, ep, a_arm, b_arm, params["_servers"][comp])
        else:
            raise RuntimeError(f"component {comp} has no executor in this build")
        exc = None
    except Exception as e:          # TrackingError, tilt abort (spill proxy), planner refusals raised as exceptions
        r = {"ok": False, "failure": "exception: " + repr(e)[:300]}; exc = type(e).__name__
    try:
        m = StageCheck.measure(ep); rule = StageCheck.ok(stage, m, ep, a_arm, b_arm)
    except Exception as e:          # e.g. a tilt abort (spill proxy) raised while the cup settles after the component returned
        m = {"error": repr(e)[:300], "grip": {s: 1.0 for s in ep.ctl}}; rule = False
        r = dict(r, ok=False, failure=(r.get("failure") or "") + " | post-check: " + repr(e)[:200]); exc = exc or type(e).__name__
    return {"component": comp, "stage": stage, "params": params, "component_ok": bool(r.get("ok")), "rule_ok": bool(rule), "ok": bool(rule) and bool(r.get("ok")),
            "failure": r.get("failure"), "exception": exc, "measure": m, "wall_s": round(time.time() - t0, 1), "sim_s": round((ep.k - k0) / CL.PHYS_HZ, 2)}


# ------------------------------------------------------------------------------------------------ state snapshot / seed
def snapshot(ep):
    arms = {}
    for s, c in ep.ctl.items():
        qt, gt = ep.tgt[s]
        arms[s] = {"full": [float(v) for v in c.q()], "tgt_q": [float(v) for v in qt], "tgt_g": float(gt)}
    objs = {o["id"]: CL.T.body_pose(f"{CL.T.task_path}/{o['id']}") for o in ep.sc["objects"]}
    return {"arms": arms, "objects": objs, "fill": ep.fill_fraction, "panel": copy.deepcopy(ep.panel.state), "k": ep.k}


_RP = {}


def _rigid(path):
    from isaacsim.core.experimental.prims import RigidPrim
    if path not in _RP:
        _RP[path] = RigidPrim(path)
    return _RP[path]


def seed(c, ep, snap):
    """Imagination table only: copy the real table's state (station frame) onto this table. Privileged oracle tier.
    Order: machine/fill first (USD mass edits), then joints, then object poses through the PhysX tensor view, then a
    short settle; the result is checked against the snapshot and reported."""
    diag = {}
    ep.k = snap["k"]; ep.panel.state = copy.deepcopy(snap["panel"])
    if ep.fill_dynamic and snap["fill"] is not None and snap["fill"] != ep.fill_fraction:
        ep.set_fill(snap["fill"])
    for s, ctl in ep.ctl.items():
        full = np.asarray(snap["arms"][s]["full"], float).reshape(1, -1)
        ctl.a.set_dof_positions(full); ctl.a.set_dof_position_targets(full); ctl.a.set_dof_velocities(np.zeros_like(full))
        ep.tgt[s] = (np.asarray(snap["arms"][s]["tgt_q"], float), float(snap["arms"][s]["tgt_g"]))
    off = np.asarray(c.offset, float)
    for oid, pz in snap["objects"].items():
        rp = _rigid(f"{CL.T.task_path}/{oid}"); diag.setdefault("tensor_valid", []).append(bool(rp.is_physics_tensor_entity_valid()))
        rp.set_world_poses(positions=[(np.asarray(pz["pos"], float) + off).tolist()], orientations=[list(pz["quat"])])
        rp.set_velocities(linear_velocities=[[0.0, 0.0, 0.0]], angular_velocities=[[0.0, 0.0, 0.0]])
    want = snap["objects"][ep.sc["objects"][0]["id"]]
    diag["cup_err_mm_before_step"] = round(float(np.linalg.norm(np.asarray(CL.T.body_pose(ep.obj_path)["pos"]) - np.asarray(want["pos"]))) * 1000, 2)
    ep.step(CL.SUB * 2)
    pz = CL.T.body_pose(ep.obj_path)
    err_mm = float(np.linalg.norm(np.asarray(pz["pos"]) - np.asarray(want["pos"]))) * 1000
    qerr = max(float(np.max(np.abs(np.asarray(ep.ctl[s].q())[ep.ctl[s].arm_idx] - np.asarray(snap["arms"][s]["full"])[ep.ctl[s].arm_idx]))) for s in ep.ctl)
    return {"cup_err_mm": round(err_mm, 2), "arm_err_rad": round(qerr, 4), "ok": err_mm < 3.0 and qerr < 0.02, **diag}


# ------------------------------------------------------------------------------------------------ critic (logged predictor)
def critic_async(frame_rgb, question, out_path, log):
    """Cosmos-Reason2 rating of an end-of-rollout bird-eye frame, in a background thread (never blocks physics).
    Logged as a second predictor only; the choice uses the rollout outcome."""
    def work():
        rec = {"question": question}
        try:
            import requests
            from PIL import Image
            env = {}
            for line in open(os.path.expanduser("~/.config/crossbot/vllm.env")):
                if "=" in line and not line.startswith("#"):
                    k_, v_ = line.strip().split("=", 1); env[k_] = v_.strip().strip('"')
            key = env.get("VLLM_API_KEY") or env.get("API_KEY") or next(iter(env.values()), "")
            buf = io.BytesIO(); Image.fromarray(frame_rgb).save(buf, format="JPEG", quality=90); Image.fromarray(frame_rgb).save(out_path)
            b64 = base64.b64encode(buf.getvalue()).decode()
            hdr = {"Authorization": "Bearer " + key}
            model = requests.get("http://127.0.0.1:8001/v1/models", headers=hdr, timeout=20).json()["data"][0]["id"]
            body = {"model": model, "max_tokens": 2500, "temperature": 0.0,
                    "messages": [{"role": "system", "content": "You are a helpful assistant. Answer the question in the following format: <think>\nyour reasoning\n</think>\n\n<answer>\nyour answer\n</answer>."},
                                 {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64}},
                                                              {"type": "text", "text": question + " Answer with one line 'P=<probability between 0 and 1>' at the end."}]}]}
            t0 = time.time(); r = requests.post("http://127.0.0.1:8001/v1/chat/completions", json=body, headers=hdr, timeout=900)
            js = r.json()
            if "choices" not in js:
                raise RuntimeError(f"critic HTTP {r.status_code}: {str(js)[:200]}")
            msg = js["choices"][0]["message"]; txt = msg.get("content") or ""; rec["model"] = model
            import re
            rsn = msg.get("reasoning") or msg.get("reasoning_content") or ""
            mm = re.findall(r"P\s*=\s*([01](?:\.\d+)?)", txt) or re.findall(r"P\s*=\s*([01](?:\.\d+)?)", rsn)
            rec.update({"p": float(mm[-1]) if mm else None, "answer": txt[-400:], "reasoning_chars": len(rsn), "s": round(time.time() - t0, 1), "frame": str(out_path)})
        except Exception as e:
            rec["error"] = repr(e)[:300]
        log(rec)
    th = threading.Thread(target=work, daemon=True); th.start(); return th


# ------------------------------------------------------------------------------------------------ harness
class HarnessRun:
    def __init__(self, cfg_path):
        self.cfg = json.load(open(cfg_path)); self.cfg_path = cfg_path
        root = Path(__file__).resolve().parents[3]
        self.cards = json.load(open(root / self.cfg.get("cards", "tools/eval/northstar/cards.json")))
        self.out = Path(self.cfg["out_dir"]); self.out.mkdir(parents=True, exist_ok=True)
        self.dec = open(self.out / "decisions.jsonl", "a"); self.lock = threading.Lock(); self.critics = []
        self.mode = self.cfg.get("mode", "C4")

    def log(self, kind, **kw):
        with self.lock:
            self.dec.write(json.dumps(_jsonable({"t": round(time.time(), 2), "kind": kind, **kw})) + "\n"); self.dec.flush()

    # card-based selection (protocol section 4)
    def choose(self, stage, group):
        cands = []
        for name, card in self.cards["components"].items():
            if card["stage"] != stage or name not in self.cfg.get("enabled_components", [n_ for n_ in self.cards["components"] if n_.startswith("expert.")]):
                continue
            h = card.get("history", {}).get(group, {"n": 0, "s": 0}); est = (h["s"] + 1) / (h["n"] + 2)
            cands.append({"component": name, "n": h["n"], "s": h["s"], "estimate": round(est, 3), "kind": card["kind"]})
        cands.sort(key=lambda d: (-d["estimate"], 0 if d["kind"] == "scripted" else 1))
        return cands

    def run(self, c, ep):
        sc = ep.sc; g = sc["goal"]; a_arm = g.get("arm") or "left"; b_arm = "right" if a_arm == "left" else "left"
        group = (self.cfg.get("scene_groups") or {}).get(str(c.i), self.cfg.get("scene_group", "dev_in_range")); stages = []; attempts = 0; t_ep = time.time(); look_wall = 0.0; look_wait_ticks = 0
        self.log("episode_start", table=c.i, episode=ep.job.name, mode=self.mode, group=group, arm_a=a_arm, handover=g.get("xy"), cfg=self.cfg)
        try:
            for stage, sname in STAGES:
                if stage == "S3":
                    br = brew_wait(ep); stages.append({"stage": "brew", **br}); self.log("brew", table=c.i, **br)
                    if not br["ok"]:
                        return self._done(c.i, False, f"brew: {br}", stages, attempts, t_ep, look_wall, look_wait_ticks)
                cands = self.choose(stage, group)
                if not cands:
                    return self._done(c.i, False, f"{stage}: no applicable component", stages, attempts, t_ep, look_wall, look_wait_ticks)
                comp = cands[0]["component"]; reason = "best card estimate"
                forced = (self.cfg.get("force") or {}).get(stage)
                if forced:          # stage-isolated evaluation (protocol section 3): expert prefix, the named component for this stage
                    comp = forced; reason = "forced by condition config"
                srv = json.loads(json.dumps(self.cfg.get("policy_servers", {})))
                pt = (self.cfg.get("policy_port_by_table") or {}).get(str(c.i))
                if pt:                                         # one policy server per table (separate action queues)
                    for v_ in srv.values():
                        v_["port"] = int(pt)
                params = {} if comp.startswith("expert.") else {"_servers": srv}
                if self.mode == "C5" and stage == "S3" and LOOK["slots"]:
                    choice, info, wall, waited = self.lookahead_handover(c, ep, a_arm, b_arm)
                    look_wall += wall; look_wait_ticks += waited; params = {"handover_offset_xy": choice}
                    reason = "lookahead D1 " + json.dumps(info.get("summary"))
                self.log("decision", table=c.i, stage=stage, candidates=cands, chosen=comp, params=params, reason=reason)
                r = run_component(comp, stage, ep, a_arm, b_arm, params); attempts += 1
                self.log("outcome", table=c.i, **r); stages.append(r)
                if not r["ok"] and self.cfg.get("recovery", True) and stage != "S2":
                    holding = r["measure"]["grip"][a_arm if stage != "S4" else b_arm] >= GRIP_OPEN
                    if not holding:
                        side = a_arm if stage != "S4" else b_arm; h = _home(ep, side)
                        self.log("recovery", table=c.i, stage=stage, action="curobo.home then retry", home=h)
                        r = run_component(comp, stage, ep, a_arm, b_arm, params); attempts += 1; r["recovery"] = True
                        self.log("outcome", table=c.i, **r); stages.append(r)
                    else:
                        self.log("recovery", table=c.i, stage=stage, action="none: cup still held", skipped=True)
                if not r["ok"]:
                    return self._done(c.i, False, f"{stage}: {r.get('failure') or 'completion rule not met'}", stages, attempts, t_ep, look_wall, look_wait_ticks)
                if self.cfg.get("stop_after") == stage:        # stage-isolated evaluation ends after the evaluated stage
                    return self._done(c.i, True, None, stages, attempts, t_ep, look_wall, look_wait_ticks)
            return self._done(c.i, True, None, stages, attempts, t_ep, look_wall, look_wait_ticks)
        except Exception as e:
            self.log("harness_error", table=c.i, error=repr(e), trace=traceback.format_exc()[-1500:])
            return self._done(c.i, False, "harness exception: " + repr(e)[:300], stages, attempts, t_ep, look_wall, look_wait_ticks)
        finally:
            LOOK["done"] = True

    def _done(self, table, ok, failure, stages, attempts, t_ep, look_wall, look_wait_ticks):
        for th in self.critics:
            th.join(timeout=600)
        out = {"ok": ok, "failure": failure, "harness": {"mode": self.mode, "stages": stages, "attempts": attempts, "failed_attempts": sum(1 for s in stages if s.get("stage") in ("S1", "S2", "S3", "S4") and not s.get("ok")),
               "wall_s": round(time.time() - t_ep, 1), "lookahead_wall_s": round(look_wall, 1), "lookahead_wait_sim_s": round(look_wait_ticks / CL.PHYS_HZ, 2)}}
        self.log("episode_end", table=table, ok=ok, failure=failure, attempts=attempts, lookahead_wall_s=look_wall)
        return out

    # ---------------------------------------------------------------------------------------- lookahead D1 (C5)
    def lookahead_handover(self, c, ep, a_arm, b_arm):
        offs = self.cfg.get("lookahead", {}).get("handover_offsets_m", [[0.0, 0.0], [0.015, 0.0], [-0.015, 0.0]])
        slots = sorted(LOOK["slots"])[: len(offs)]; t0 = time.time(); k0 = ep.k
        snap = snapshot(ep); LOOK["seq"] += 1; rid = LOOK["seq"]
        LOOK["results"] = {}; LOOK["req"] = {"id": rid, "kind": "handover", "snap": snap, "assign": {s: offs[n] for n, s in enumerate(slots)}, "a_arm": a_arm, "b_arm": b_arm}
        cap = int(self.cfg.get("lookahead", {}).get("max_wait_sim_s", 240) * CL.PHYS_HZ); ph = ep.phase; ep.phase = "lookahead_wait"
        while len(LOOK["results"]) < len(slots) and ep.k - k0 < cap:
            ep.step(1)
        res = dict(LOOK["results"]); LOOK["req"] = None; ep.phase = ph
        cands = []
        for n, s in enumerate(slots):
            rr = res.get(s) or {"pred": 0, "timeout": True}
            cands.append({"slot": s, "offset": offs[n], **rr})
        best = max(cands, key=lambda d: (d.get("pred", 0), d["offset"] == [0.0, 0.0]))
        wall = time.time() - t0; waited = ep.k - k0
        info = {"request": rid, "candidates": cands, "chosen": best["offset"], "summary": [(d["offset"], d.get("pred")) for d in cands]}
        self.log("lookahead", decision="D1_handover", wall_s=round(wall, 1), wait_sim_s=round(waited / CL.PHYS_HZ, 2), **info)
        return best["offset"], info, wall, waited

    def imagine(self, c, ep):
        """Imagination worker (table role 'imagination'): never recorded; seeds from the real table on request."""
        ep.w = None; done_ids = set(); log = []
        for o in ep.sc["objects"]:          # tensor views created before the first request (warm-up), not mid-rollout
            try:
                _rigid(f"{CL.T.task_path}/{o['id']}")
            except Exception as e:
                self.log("imagination_view_error", table=c.i, object=o["id"], error=repr(e)[:300])
        LOOK["slots"].append(c.i)
        while not LOOK["done"]:
            req = LOOK["req"]
            if req and c.i in req["assign"] and req["id"] not in done_ids:
                done_ids.add(req["id"]); t0 = time.time(); k0 = ep.k
                sd = seed(c, ep, req["snap"]); rr = {"seed": sd}
                if not sd["ok"]:
                    rr.update({"pred": 0, "why": "seed check failed"})
                else:
                    off = req["assign"][c.i]; a_arm, b_arm = req["a_arm"], req["b_arm"]
                    r3 = run_component("expert.from_spout", "S3", ep, a_arm, b_arm, {"handover_offset_xy": off})
                    rr["S3"] = {k: r3[k] for k in ("ok", "rule_ok", "component_ok", "failure", "exception")}
                    if r3["ok"]:
                        r4 = run_component("expert.to_tray", "S4", ep, a_arm, b_arm, {})
                        rr["S4"] = {k: r4[k] for k in ("ok", "rule_ok", "component_ok", "failure", "exception")}
                    rr["pred"] = int(bool(r3["ok"]) and bool(rr.get("S4", {}).get("ok")))
                    fr = self._frame(c)
                    if fr is not None and self.cfg.get("lookahead", {}).get("critic", True):
                        p = self.out / f"look_r{req['id']}_t{c.i}.png"
                        q = "This is the end of a simulated robot rollout. Task: the coffee cup was moved from under the coffee outlet to the handover spot and then onto the tray, upright and released. Did the task succeed?"
                        self.critics.append(critic_async(fr, q, p, lambda rec, rid=req["id"], slot=c.i: self.log("critic", request=rid, slot=slot, **rec)))
                rr.update({"wall_s": round(time.time() - t0, 1), "sim_s": round((ep.k - k0) / CL.PHYS_HZ, 2)})
                LOOK["results"][c.i] = rr; log.append(rr)
                self.log("imagination_rollout", request=req["id"], slot=c.i, offset=req["assign"][c.i], **rr)
            else:
                ep.step(1)
        return {"ok": True, "role": "imagination", "failure": None, "rollouts": log}

    @staticmethod
    def _frame(c):
        rg = c.rigs.get("bird_eye") if getattr(c, "rigs", None) else None
        if rg is None:
            return None
        try:
            raw = rg.fetch()
            return None if raw is None else np.ascontiguousarray(rg.process(raw)["rgb"][..., :3])
        except Exception:
            return None


# ------------------------------------------------------------------------------------------------ learned skills (policy_server.py)
_SKILL_K = {"S1": 1, "S2": 2, "S3": 3, "S4": 4}


def _policy_stage(stage, ep, a_arm, b_arm, srv):
    """One learned skill through tools/eval/policy_server.py with the EXACT observation/action contract, interpolation,
    tick caps and ending rule of tools/eval/policy_client.py (ending rule reads simulator truth; evaluation only)."""
    import policy_client as PC
    from multiprocessing.connection import Client
    from crossbot.hal.contract import gripper_sim_from_norm
    if ep.w is None:
        raise RuntimeError("learned skills need the recorder (observations are the recorded frames)")
    if not hasattr(ep, "_ns_tap"):
        ep._ns_tap = PC._Tap(ep)
    tap = ep._ns_tap; k = _SKILL_K[stage]; name, task, cap = PC.SKILLS[k - 1]
    cap = int(round(cap * float(os.environ.get("CROSSBOT_CAP_SCALE", "1"))))   # longer step limit for re-checks; 1 = standard protocol
    key = open(os.path.expanduser(srv["authkey_file"]), "rb").read().strip()
    conn = Client(("127.0.0.1", int(srv["port"])), authkey=key); conn.send({"op": "hello"}); hello = conn.recv()
    prev = np.concatenate([ep.tgt["left"][0], [gripper_norm_from_sim(float(ep.tgt["left"][1]))], ep.tgt["right"][0], [gripper_norm_from_sim(float(ep.tgt["right"][1]))]]).astype(float)
    g = ep.sc["goal"]; tray = ep.sc["fixtures"]["tray"]["pos"]; st = {"pos_prev": None, "max_btn": 0.0}; lat = []

    # Execution speed (Dhruv 2026-12-12): CROSSBOT_EXEC_SPEED=0.1 spreads every policy action over 10 recorded frames,
    # so the arm follows the same targets at 10% of the trained velocity. 1 = standard protocol.
    speed = float(os.environ.get("CROSSBOT_EXEC_SPEED", "1")); K = max(1, int(round(1.0 / speed)))
    # Stop the rollout once the cup has fallen (tilt above this many degrees); unset = standard protocol.
    fall_deg = float(os.environ["CROSSBOT_STOP_TILT_DEG"]) if os.environ.get("CROSSBOT_STOP_TILT_DEG") else None

    def tick(target):
        nonlocal prev
        n0 = tap.n; i = 0
        while tap.n - n0 < K:
            f = min(1.0, (i + 1) / (CL.SUB * K)); v = prev + (target - prev) * f
            ep.tgt["left"] = (v[0:7].copy(), gripper_sim_from_norm(v[7])); ep.tgt["right"] = (v[8:15].copy(), gripper_sim_from_norm(v[15]))
            ep.step(1); i += 1
        prev = target.copy()

    def cond():
        L = tap.last; p = np.asarray(L["object_pose"]["pos"], float); q = L["object_pose"]["quat"]
        spd = 0.0 if st["pos_prev"] is None else float(np.linalg.norm(p - st["pos_prev"])) * PC.FPS
        st["pos_prev"] = p; rest = spd < PC.REST_MPS and PC._tilt(q) < PC.UPRIGHT
        gl, gr = L["armst"][a_arm]["gripper"], L["armst"][b_arm]["gripper"]; b = L.get("buttons") or {}
        near = lambda xy, t: float(np.linalg.norm(p[:2] - np.asarray(xy[:2], float))) < t
        if k == 1: return gl < PC.GRIP_OPEN and near(g["spout"]["xy"], PC.POS_TOL) and rest
        if k == 2:
            bt = float(b.get("one_cup", 0.0)); st["max_btn"] = max(st["max_btn"], bt)
            oth = max([v for kk, v in b.items() if kk != "one_cup"] or [0.0])
            return st["max_btn"] >= PC.PRESS_M and bt < PC.RELEASED_M and (L.get("machine") or {}).get("brewing") == "one_cup" and oth < PC.RELEASED_M
        if k == 3: return gl < PC.GRIP_OPEN and near(g["xy"], PC.POS_TOL) and rest
        return gr < PC.GRIP_OPEN and near(tray, 0.25) and rest

    if tap.last is None:
        tick(prev)
    conn.send({"op": "start", "skill": k, "task": task}); conn.recv(); ep.phase = f"policy_{name}"; ep.chain_stage = name
    held = still = t = 0; fell = False
    while t < cap:
        L = tap.last; a_ = L["armst"]
        state = a_["left"]["q"] + [a_["left"]["gripper"]] + a_["right"]["q"] + [a_["right"]["gripper"]]
        imgs = {f"observation.images.{c}": [np.ascontiguousarray(L["frames"][c]["rgb"][..., :3]).tobytes(), list(L["frames"][c]["rgb"][..., :3].shape)] for c in PC.CAMS}
        conn.send({"op": "act", "state": state, "images": imgs}); r = conn.recv()
        if "error" in r:
            raise RuntimeError(r["error"])
        act = np.asarray(r["action"], float); lat.append(r["ms"])
        still = still + 1 if float(np.max(np.abs(act - prev))) < PC.STILL_RAD else 0
        tick(act); t += 1
        held = held + 1 if cond() else 0
        if held >= PC.HOLD_T and still >= PC.STILL_T:
            break
        if fall_deg is not None and PC._tilt(tap.last["object_pose"]["quat"]) > fall_deg:
            fell = True
            break
    try:
        conn.send({"op": "bye"}); conn.recv(); conn.close()
    except Exception:
        pass
    return {"ok": held >= PC.HOLD_T and not fell, "failure": "cup fell" if fell else (None if held >= PC.HOLD_T else ("cap" if t >= cap else "condition lost")), "ticks": t, "cap": cap,
            "exec_speed": speed, "frames_per_action": K,
            "policy": hello.get("name"), "latency_ms_p50": float(np.median(lat)) if lat else None}
