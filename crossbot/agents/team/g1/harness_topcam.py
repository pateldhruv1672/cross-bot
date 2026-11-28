"""OFFLINE harness for the G1 top-camera team layer (g1TopCamera/teamLayer). No Isaac, no robot, no machine or claim changes.

    env -u PYTHONPATH <crossbot venv python> -m crossbot.agents.team.g1.harness_topcam --out DIR --scenario ok|qwen|missing|stale|mismatch|rotated

Smallest unloaded path: observe (producer top_view) -> shared memory -> planner chooses look_around or advance -> core
prediction_check (Cosmos-Reason2-8B service) on EXACTLY the cited top-camera frame -> veto-only G1 Safety -> execution through the
strict core live bridge (CoreLiveWorldServer, route g1=g1, file protocol) -> re-observe.
REAL: core live bridge, G1 team graph (build_team), prediction_check + Cosmos, Safety, skills dispatch, Neo4j test namespace.
STUBBED (labelled, never robot evidence): the executor (thread on the file protocol publishing the producer contract of
g1TopCamera/skillLayer/observationContract: status, frame_id, t_wall, age_s, max_age_s 0.5, pose_est, rgb {path, frame_id, sha256},
sectors[12] {bearing_deg, nearest_return_m, floor_observed_to_m, bounded_by, points}, frames in top/<id>_rgb.png, ring of 150;
NO people, NO tables: unknown); planner choices are scripted except in --scenario qwen (real Qwen3.5-35B, stopped after 2 plans);
shared-memory fixtures for the deliver_tray preconditions (operator_fixture). --scenario qwen: the claim is answered by the
harness (no paid call) and EVERY other model call counts against --qwen-plans (hard stop). Live skills: look_around, advance, approach (+carry in g1l1)."""
from __future__ import annotations
import argparse, hashlib, json, math, os, secrets, threading, time, traceback
from pathlib import Path


class StubExecutor(threading.Thread):
    """Publishes the producer contract of skill layer 1a27640 (top_view.json + ready.json top_view, top_view_perceived.json,
    coverage_req -> coverage_res). Values are synthetic; nothing is measured."""

    def __init__(self, d: Path, pose, evidence_img: str, people="ok", holding=False):
        super().__init__(daemon=True)
        self.d, self.pose, self.ev, self.people_mode, self.holding = d, list(pose), evidence_img, people, holding
        self.mode, self.n, self.stop_ev, self.done, self.cmds, self.frames, self.cov = "ok", 0, threading.Event(), set(), [], [], []
        self.person_close, self.obstacle = False, False
        for sub in ("cmd", "res", "top", "coverage_req", "coverage_res"):
            (d / sub).mkdir(parents=True, exist_ok=True)
        self.last_view, self.perceived = None, None
        self.new_frame(); self.publish()

    def _pose_est(self):
        return {"x": self.pose[0], "y": self.pose[1], "yaw_deg": self.pose[3], "sigma_xy_m": 0.05, "sigma_yaw_deg": 1.0,
                "t_sim": self.n * 0.2, "source": "leg odometry (stub)"}

    def _lab(self, xy):
        y = math.radians(self.pose[3])
        return [round(self.pose[0] + xy[0] * math.cos(y) - xy[1] * math.sin(y), 3), round(self.pose[1] + xy[0] * math.sin(y) + xy[1] * math.cos(y), 3)]

    def new_frame(self):
        from PIL import Image, ImageDraw
        self.n += 1
        fid = f"f{self.n:05d}"
        p = self.d / "top" / f"{fid}_rgb.png"
        im = Image.new("RGB", (640, 480), (200, 196, 188)); dr = ImageDraw.Draw(im)
        dr.rectangle([0, 300, 640, 480], fill=(150, 140, 120)); dr.rectangle([220, 200, 420, 300], fill=(110, 80, 50))
        dr.text((10, 10), f"SYNTHETIC HARNESS FRAME {fid} (g1_top_cam stub): table ahead", fill=(0, 0, 0))
        im.save(p)
        self.frames.append(fid)
        while len(self.frames) > 150:
            old = self.frames.pop(0); (self.d / "top" / f"{old}_rgb.png").unlink(missing_ok=True)
        t = time.time()
        secs = [{"bearing_deg": b, "nearest_return_m": (1.0 if b == 0 else 2.2), "floor_observed_to_m": (2.6 if abs(b) <= 30 else (0.9 if abs(b) <= 60 else None)),
                 "bounded_by": ("depth: table edge" if b == 0 else "MID-360 return"), "points": 400} for b in range(-180, 180, 30)]
        secs = [dict(s, nearest_return_m=3.4) if s["bearing_deg"] in (-30, 30) else s for s in secs]
        if self.obstacle:                                    # something appeared 0.6 m ahead
            secs = [dict(s, nearest_return_m=0.6, floor_observed_to_m=0.55, bounded_by="depth: new object") if s["bearing_deg"] == 0 else s for s in secs]
        self.last_view = {"status": "ok", "why": None, "frame_id": fid, "t_sim": round(self.n * 0.2, 2), "t_wall": t, "age_s": 0.0, "max_age_s": 0.5,
                          "pose_est": self._pose_est(), "provenance": {"camera": "harness stub", "simulator_truth_used": False},
                          "rgb": {"path": str(p), "frame_id": fid, "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "t_sim": round(self.n * 0.2, 2), "t_wall": t},
                          "depth": {"path": None, "frame_id": fid}, "sectors": secs,
                          "people": {"status": "pending", "why": "perception lags the latest frame"},
                          "tables": {"status": "pending", "why": "perception lags the latest frame"}, "source": "HARNESS STUB (synthetic, not measured)"}
        if self.n % 3 == 1:          # every 3rd frame gets its own perception result (SAM 3 latency ~0.4-0.6 s)
            pv = json.loads(json.dumps(self.last_view))
            if self.people_mode == "ok":
                pv["people"] = {"status": "ok", "frame_id": fid, "segmenter": "stub", "latency_s": 0.4,
                                "items": [({"score": 0.9, "xy_base": [0.26, 0.97], "range_m": 1.0, "bearing_deg": 75.0, "nearest_point_m": 0.9, "std_m": 0.12}
                                          if self.person_close else
                                          {"score": 0.9, "xy_base": [0.78, 2.9], "range_m": 3.0, "bearing_deg": 75.0, "nearest_point_m": 2.8, "std_m": 0.12})]}
            else:
                pv["people"] = {"status": self.people_mode, "why": f"stub: people {self.people_mode}"}
            near_base, far_base = [0.9, 0.0], [1.7, 0.0]
            pv["tables"] = {"status": "ok", "frame_id": fid, "segmenter": "stub", "latency_s": 0.4, "place_standoff_m": 0.512,
                            "place_standoff_source": "delivery_stance.STANCE_D (stub copy)",
                            "items": [{"id": "table_c", "id_source": "layout hint: nearest mapped table within 1 m (not used for geometry)",
                                       "frame": "base (x forward, y left, z up from the floor)", "frame_id": fid, "centre": [1.3, 0.0],
                                       "centre_lab": self._lab([1.3, 0.0]), "std_m": 0.06, "top_z_m": 0.75, "extent_m": [0.8, 0.8],
                                       "complete": True, "clipped_by_view": False, "score": 0.9,
                                       "sides": [{"side": "near", "edge_mid": near_base, "edge_mid_lab": self._lab(near_base), "normal_deg": 180.0,
                                                  "normal_deg_lab": round(((180.0 + self.pose[3] + 180) % 360) - 180, 1), "length_m": 0.8, "free": True,
                                                  "clear_m": 1.0, "clear_m_is_lower_bound": True, "seen_fraction": 0.97, "range_m": 0.9},
                                                 {"side": "far", "edge_mid": far_base, "edge_mid_lab": self._lab(far_base), "normal_deg": 0.0,
                                                  "normal_deg_lab": round(((0.0 + self.pose[3] + 180) % 360) - 180, 1), "length_m": 0.8, "free": None,
                                                  "clear_m": None, "clear_m_is_lower_bound": False, "seen_fraction": 0.2, "range_m": 1.7}]}]}
            self.perceived = pv

    def publish(self):
        if self.mode == "missing":
            tv, pv = None, None
        elif self.mode == "stale":
            tv = dict(self.last_view, status="stale", why="no new frame for 0.9 s", sectors=None, age_s=time.time() - self.last_view["t_wall"])
            pv = self.perceived
        else:
            tv, pv = dict(self.last_view, age_s=time.time() - self.last_view["t_wall"]), self.perceived
        for name, obj in (("top_view.json", tv), ("top_view_perceived.json", pv)):
            if obj is None:
                (self.d / name).unlink(missing_ok=True)
            else:
                tmp = self.d / (name + ".tmp"); tmp.write_text(json.dumps(obj)); tmp.replace(self.d / name)
        rd = {"state": "holding" if self.holding else "idle", "skills": ["look_around", "advance", "approach", "carry"], "robot_pose_lab": self.pose,
              "pose_source": "harness_stub_odometry", "pose_estimate": {"sigma_xy_m": 0.05},
              "loaded_motion": {"certified": False, "reason": "G1-L1 loaded motion not certified (stub copy of the executor status)"},
              "entity_aliases": {}, "t_wall": time.time(), "top_view": tv, "sensors_added": True, "stub": "harness_topcam (not an executor)"}
        tmp = self.d / "ready.tmp"; tmp.write_text(json.dumps(rd)); tmp.replace(self.d / "ready.json")

    def run(self):
        last = 0.0
        while not self.stop_ev.is_set():
            if time.time() - last > 0.2:
                if self.mode == "ok":
                    self.new_frame()
                self.publish(); last = time.time()
            for p in sorted((self.d / "coverage_req").glob("*.json")):
                out = self.d / "coverage_res" / p.name
                if out.exists():
                    continue
                req = json.loads(p.read_text())
                res = {"status": "ok", "why": None, "frame_id": req.get("frame_id") or self.last_view["frame_id"], "samples": 400, "seen": 400, "unseen": 0,
                       "seen_fraction": 1.0, "unseen_regions": [], "footprint": "loaded (tray held)" if self.holding else "unloaded",
                       "loaded_motion_certified": False, "note": "stub answer (synthetic)", "request": p.stem, "step": req.get("step")}
                self.cov.append(res)
                tmp = self.d / "coverage_res" / (p.stem + ".tmp"); tmp.write_text(json.dumps(res)); tmp.replace(out)
            for p in sorted((self.d / "cmd").glob("*.json")):
                if p.name in self.done:
                    continue
                self.done.add(p.name)
                cmd = json.loads(p.read_text()); self.cmds.append(cmd)
                res = self.answer(cmd)
                tmp = self.d / "res" / (cmd["seq"] + ".tmp"); tmp.write_text(json.dumps(res)); tmp.replace(self.d / "res" / (cmd["seq"] + ".json"))
            time.sleep(0.05)

    def answer(self, cmd):
        sk, p = cmd["skill"], cmd.get("params") or {}
        base = {"seq": cmd["seq"], "success": True, "facts": [], "evidence": [self.ev], "fallbacks": [], "measured": {}, "sim_t0": 0.0, "sim_t1": 1.0}
        if sk == "look_around":
            base["measured"] = {"views": 6, "robot_pose_lab": self.pose}
        elif sk == "advance":
            b, dd = math.radians(self.pose[3] + float(p["bearing_deg"])), float(p["distance_m"])
            self.pose = [round(self.pose[0] + dd * math.cos(b), 3), round(self.pose[1] + dd * math.sin(b), 3), 0.79, self.pose[3]]
            base["measured"] = {"walked_m": dd, "robot_pose_lab": self.pose}
        elif sk in ("approach", "navigate_to") and (p.get("stance") or p.get("approach")):
            st = p.get("stance") or (p.get("approach") or {}).get("xy")
            st = st["stance"] if isinstance(st, dict) and "stance" in st else st
            yaw = st[2] if len(st) > 2 else self.pose[3]
            self.pose = [float(st[0]), float(st[1]), 0.79, float(yaw)]
            base["measured"] = {"robot_pose_lab": self.pose}
        else:
            return {**base, "success": False, "failure_reason": f"stub executor: {sk} not simulated"}
        return base


ADV = {"skill": "advance", "params": {"bearing_deg": 0, "distance_m": 0.3}, "_cite": "right"}
SCRIPTS = {
    "ok": [{"skill": "look_around", "params": {"angle_deg": 30}, "_cite": "right"}, dict(ADV)],
    "missing": [dict(ADV, _cite=None), {"skill": "look_around", "params": {"angle_deg": 30}}],
    "stale": [dict(ADV, _sleep=6.5)],                  # run with --cited-max-age 5 (labelled) to exercise the age rule
    "changed_person": [{"skill": "approach", "params": {"table": "table_c", "side": "near"}, "_cite": "right", "_change": "person_closer"}],
    "changed_sector": [dict(ADV, _change="obstacle")],
    "live_stale": [dict(ADV, _change="live_stale")],
    "mismatch": [dict(ADV, _cite="wrong")],
    "rotated": [dict(ADV, _rotate_out=True)],
    "people_pending": [{"skill": "approach", "params": {"table": "table_c", "side": "near"}, "_cite": "right"}],
    "people_unavailable": [{"skill": "approach", "params": {"table": "table_c", "side": "near"}, "_cite": "right"}],
    "approach": [{"skill": "approach", "params": {"table": "table_c", "side": "near"}, "_cite": "right"}],
    "real_ok": [{"skill": "look_around", "params": {"angle_deg": 30}, "_cite": "right"}, dict(ADV)],
    "g1l1": [{"skill": "carry", "params": {"object": "tray", "dest": "table_c", "side": "near"}, "_assert_holding": True}, dict(ADV)],
}
SETUP = {"missing": {"mode": "missing"}, "people_pending": {"people": "pending"}, "people_unavailable": {"people": "unavailable"},
         "g1l1": {"holding": False, "carry": True, "predictor": "rules-baseline"}}


class _StopFile:
    def __init__(self, d):
        self.d = Path(d)

    def set(self):
        (self.d / "STOP").write_text("harness end")


class RealAdapter:
    """The skill layer's real G1CafeController + DirBridge (harness_realexec, in its own process) behind the StubExecutor
    interface used here."""

    def __init__(self, d: Path, frames: str, pose, use_sam3: bool, emulate_e1: bool = False, emulate_e4b: bool = False, host: str = "bridge"):
        import subprocess, sys
        self.d = Path(d); self.d.mkdir(parents=True, exist_ok=True); self.host = host
        args = [sys.executable, "-m", "crossbot.agents.team.g1.harness_realexec", "--run-dir", str(self.d), "--frames", frames, "--host", host]
        args += ([] if use_sam3 else ["--no-sam3"]) + (["--emulate-e1"] if emulate_e1 else []) + (["--emulate-e4b"] if emulate_e4b else [])
        self.proc = subprocess.Popen(args, stdout=open(self.d / "harness_exec.log", "w"), stderr=subprocess.STDOUT)
        t_end = time.time() + 60
        while not (self.d / "ready.json").exists() and time.time() < t_end:
            time.sleep(0.2)
        self.stop_ev, self.mode, self.holding, self.person_close, self.obstacle = _StopFile(self.d), "ok", False, False, False

    def start(self):
        pass

    def publish(self):
        pass                                                     # the real bridge publishes; harness modes do not apply

    @property
    def cmds(self):
        out = []
        if self.host == "hostcore":                               # the cafe host journals each started command
            p = self.d.parent / "host_journal.jsonl"
            for l in (p.read_text().splitlines() if p.exists() else []):
                try:
                    e = json.loads(l)
                except Exception:
                    continue
                if e.get("kind") == "command" and e.get("robot") == "g1":
                    out.append({"seq": e.get("seq"), "skill": e.get("skill"), "params": e.get("params")})
            return out
        p = self.d / "controller_log.jsonl"
        for l in (p.read_text().splitlines() if p.exists() else []):
            try:
                e = json.loads(l)
            except Exception:
                continue
            if e.get("ev") == "cmd":
                out.append(e["cmd"])
        return out

    @property
    def cov(self):
        return [json.loads(p.read_text()) for p in sorted((self.d / "coverage_res").glob("*.json"))] if (self.d / "coverage_res").is_dir() else []

    def results(self):
        out = []
        for p in sorted((self.d / "res").glob("*.json")):
            try:
                out.append(json.loads(p.read_text()))
            except Exception:
                pass
        return out

    def summary(self):
        try:
            self.proc.wait(10)
        except Exception:
            pass
        p = self.d / "harness_exec.json"
        return json.loads(p.read_text()) if p.exists() else None


class ScriptedPlanner:
    model = "SCRIPTED-HARNESS (stands in for qwen3.5-35b-a3b)"

    def __init__(self, out, exe, ctx, script):
        self.out, self.exe, self.ctx, self.script, self.i, self.last_meta, self.log = out, exe, ctx, list(script), 0, {}, []

    def ask(self, prompt):
        o, txt, dt = self.ask_json(prompt); return txt, dt

    def ask_json(self, prompt, key="plan", seed=None):
        (self.out / "prompts").mkdir(exist_ok=True)
        (self.out / "prompts" / f"{len(self.log) + 1:02d}_{key}.txt").write_text(prompt)
        self.last_meta = {"seed": 0, "finish_reason": "stop", "provider": "harness-script"}
        if key == "claim":
            self.log.append({"key": key}); o = {"claim": True, "why": "harness"}; return o, json.dumps(o), 0.0
        if key != "plan" or self.i >= len(self.script):
            raise RuntimeError("harness script finished")
        st = dict(self.script[self.i]); self.i += 1
        cf = self.ctx.extra.get("g1_cited_frame")
        cite = st.pop("_cite", "right")
        if cite == "right" and cf:
            st["frame_id"] = cf["frame_id"]
        elif cite == "wrong":
            st["frame_id"] = "f-not-the-cited-one"
        if st.pop("_assert_holding", False):              # operator fixture mid-task: the tray is in the G1's hands (no pick simulated)
            self.ctx.canvas.g.assert_fact("tray", "held_by", self.ctx.robot, time.time(), observer="operator", source="operator_fixture",
                                          evidence=["harness_topcam g1l1 setup"])
            self.exe.holding = True; self.exe.publish()
        ch = st.pop("_change", None)
        if ch == "person_closer":
            self.exe.person_close = True
        elif ch == "obstacle":
            self.exe.obstacle = True
        elif ch == "live_stale":
            self.exe.mode = "stale"
        if ch:
            time.sleep(1.2)                                   # let the stub publish newer frames (perceived every 3rd frame)
        nap = st.pop("_sleep", 0)
        if nap:
            time.sleep(nap)                                   # a slow decision: the cited frame ages past cited_max_age_s
        if st.pop("_rotate_out", False) and cf:
            Path(cf["path"]).unlink(missing_ok=True)         # the producer's ring rotated the cited frame out
        mode = st.pop("_mode_after", None)
        if mode:
            self.exe.mode = mode; self.exe.publish()
        self.log.append({"key": key, "step": st, "cited": cf, "mode_after": mode})
        self.log[-1]["cited"] = {k: v for k, v in (cf or {}).items() if k != "obs"} or None
        o = {"reasoning": "harness script", "plan": [st]}
        return o, json.dumps(o), 0.0


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--scenario", default="ok", choices=sorted(SCRIPTS) + ["qwen"])
    ap.add_argument("--pack", default="coffee_lab"); ap.add_argument("--qwen-plans", type=int, default=2)
    ap.add_argument("--executor", default="stub", choices=["stub", "real"], help="real = skill layer G1CafeController + DirBridge on a stub body")
    ap.add_argument("--frames", default="fixture", choices=["fixture", "tc_r1"])
    ap.add_argument("--host", default="bridge", choices=["bridge", "hostcore"], help="real executor driven by DirBridge or by the real cafe_host_core slot")
    ap.add_argument("--prompt-when-stale", action="store_true", help="LABELLED replay of v13_r1: build each planner prompt only once the "
                    "published top_view.json is stale (> 0.5 s), as at every prompt at RTF 0.18")
    ap.add_argument("--sam3", action="store_true", help="opt-in: real SAM 3 on the shared 127.0.0.1:18741 server. Off by default: a client\n"
                    "that exits mid-request crashed that single-client server (BrokenPipe, 2026-11-28 06:08)")
    ap.add_argument("--emulate-e4b", action="store_true", help="LABELLED emulation: executor refreshes ready.json on each published frame")
    ap.add_argument("--emulate-proposal", action="store_true", help="LABELLED emulation of contractChanges E1+E2 (not the skill layer's code)")
    ap.add_argument("--task", default="deliver_tray", choices=["deliver_tray", "stand_at_guest_table"])
    ap.add_argument("--cited-max-age", type=float, default=None, help="override G1Limits.cited_max_age_s (labelled proposal setting)")
    a = ap.parse_args(argv)
    out = Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    su = SETUP.get(a.scenario, {})
    os.environ["CROSSBOT_TEAM_MODE"] = "team"
    os.environ["CROSSBOT_G1_LIVE_SKILLS"] = "look_around,advance,approach" + (",carry" if su.get("carry") else "")
    if su.get("predictor"):
        os.environ["CROSSBOT_PREDICTOR"] = su["predictor"]          # labelled: isolates Safety S14 + 2fa607e terminal behaviour
    for k in ("CROSSBOT_G1_DEMO_TABLE", "CROSSBOT_G1_AUTHORED_APPROACH", "CROSSBOT_G1_READY"):
        os.environ.pop(k, None)
    from crossbot.core.envpack import load_envpack
    from crossbot.core.resume import load_resumes
    from crossbot.core.world import SymbolicWorld
    from crossbot.memory.canvas import SharedCanvas
    from crossbot.memory.events import EventLog
    from crossbot.memory.store_neo4j import Neo4jStore
    from crossbot.runtime.logclient import HandoverLog
    from crossbot.skills.catalog import load_catalog
    from crossbot.skills.registry import load_registry
    from crossbot.tasks import handover as H
    from crossbot.agents.team.core.live import CoreLiveWorldServer
    from crossbot.agents.team.core import proc as P
    from crossbot.agents.team.g1 import memory as M, build_team
    import crossbot.agents.team.g1.navigation as NAV, crossbot.agents.team.g1.safety as SAF
    from langgraph.checkpoint.memory import MemorySaver
    reads = []
    _ap = M.approach_pose
    def probe(pri, eid, *x, **k):
        reads.append({"id": eid, "stack": [f"{f.name}:{f.lineno}" for f in traceback.extract_stack()[-4:-1]]}); return _ap(pri, eid, *x, **k)
    M.approach_pose = NAV.M.approach_pose = SAF.M.approach_pose = probe
    from PIL import Image
    ev = out / "evidence_head_cam.jpg"; Image.new("RGB", (320, 240), (40, 120, 40)).save(ev)   # an image the core fallback WOULD pick
    live = out / "live"
    if a.prompt_when_stale:
        # LABELLED harness setting (not team behaviour): each prompt is built while the published view is stale, reproducing the
        # v13_r1 condition (perceived 0.55-1.38 s, latest 0.60-1.14 s at every prompt) deterministically
        from crossbot.agents.team.g1 import planner as _GP
        _orig_cv = _GP.G1Planner.cite_view
        def _cite_when_stale(self, state, _o=_orig_cv, _f=live / "g1" / "top_view.json"):
            # first wait (<= 10 s) until SAM 3 has finished some frame, as when a task arrives after start-up in Isaac
            t_ppl = time.time() + 10.0
            while time.time() < t_ppl:
                try:
                    if any((json.loads(p.read_text()).get("people") or {}).get("status") == "ok" for p in (_f.parent / "top").glob("*_obs.json")):
                        break
                except Exception:
                    pass
                time.sleep(0.1)
            t_end = time.time() + 3.0
            while time.time() < t_end:
                try:
                    if json.loads(_f.read_text()).get("status") != "ok":
                        break
                except Exception:
                    pass
                time.sleep(0.05)
            return _o(self, state)
        _GP.G1Planner.cite_view = _cite_when_stale
    if a.executor == "real":
        exe = RealAdapter(live / "g1", a.frames, (0.0, 0.0, 0.0), use_sam3=a.sam3, emulate_e1=a.emulate_proposal, emulate_e4b=a.emulate_e4b, host=a.host)
    else:
        exe = StubExecutor(live / "g1", [5.25, 7.0, 0.79, 180.0], str(ev), people=su.get("people", "ok"), holding=bool(su.get("holding")))
        if su.get("mode"):
            exe.mode = su["mode"]; exe.publish()
    exe.start()
    pack, cat = load_envpack(a.pack), load_catalog()
    world = SymbolicWorld(pack, load_resumes(), cat, load_registry(pack.registry))
    key = secrets.token_hex(16)
    CoreLiveWorldServer.live_dir, CoreLiveWorldServer.routes = live, {"g1": "g1"}
    CoreLiveWorldServer.pack_types = {e.id: e.type for e in pack.load_priors().entities}
    CoreLiveWorldServer.timeout_s = 60.0
    srv = CoreLiveWorldServer(world, key.encode()).start()
    ns = f"test:agent_teams:g1topcam:{a.scenario}:{int(time.time())}:{secrets.token_hex(3)}"
    ctx = P.build_context("g1", a.pack, ns, tuple(srv.address), key, out / "local", backend="live",
                          planner=("qwen" if a.scenario == "qwen" else "none"), mode="team")
    http_calls = []
    if a.scenario == "qwen":
        import urllib.request as _ur
        _orig_urlopen = _ur.urlopen
        def capped_urlopen(req, *x, **k):                  # HARD cap at the HTTP layer: every OpenRouter request counts
            url = req.full_url if hasattr(req, "full_url") else str(req)
            if "openrouter.ai" in url:
                if len(http_calls) >= a.qwen_plans:
                    http_calls.append({"url": url.split("?")[0], "refused": True, "t": time.time()})
                    raise RuntimeError(f"harness HTTP cap: {a.qwen_plans} OpenRouter requests already sent")
                rec = {"url": url.split("?")[0], "t_start": time.time()}
                http_calls.append(rec)
                resp = _orig_urlopen(req, *x, **k)
                rec["t_headers_s"] = round(time.time() - rec["t_start"], 2)
                return resp
            return _orig_urlopen(req, *x, **k)
        _ur.urlopen = capped_urlopen
    if a.scenario == "qwen":
        q = ctx.planner; n = {"plans": 0}; inner = q.ask_json
        def limited(prompt, key="plan", seed=None, _i=inner):
            (out / "prompts").mkdir(exist_ok=True)
            if key == "claim":                               # labelled: claim answered by the harness, no paid call
                o = {"claim": True, "why": "harness (claim not sent to the model)"}
                return o, json.dumps(o), 0.0
            n["plans"] += 1                                  # second cap (model-call level); the HTTP-layer cap above is binding
            if n["plans"] > a.qwen_plans:
                http_calls.append({"url": "model-level cap", "refused": True, "t": time.time()})
                raise RuntimeError(f"harness stop after {a.qwen_plans} real Qwen calls")
            (out / "prompts" / f"{n['plans']:02d}_{key}.txt").write_text(prompt)
            return _i(prompt, key=key, seed=seed) if seed is not None else _i(prompt, key=key)
        q.ask_json = limited
    team = build_team(ctx)
    if a.scenario != "qwen":
        ctx.planner = ScriptedPlanner(out, exe, ctx, SCRIPTS[a.scenario])
    lim = ctx.extra["check_frame"].__defaults__[1]
    if a.cited_max_age is not None:
        object.__setattr__(lim, "cited_max_age_s", float(a.cited_max_age))
    frames = []
    hook = ctx.extra["check_frame"]
    def hook_probe(state, _h=hook):
        r = _h(state); frames.append({"step": (state.get("step") or {}).get("skill"), "step_frame_id": (state.get("step") or {}).get("frame_id"),
                                      "cited": ctx.extra.get("g1_cited_frame"), "returned": r}); return r
    ctx.extra["check_frame"] = hook_probe
    emulated = []
    if a.emulate_proposal and a.executor == "real":
        # E1 (proposal) is emulated inside the executor process (harness_realexec --emulate-e1).
        # E2 is native since composeFixes (G1Skills binds frame_id = S19 live frame, cited_frame_id = decision frame).
        emulated = ["E1 coverage answered on held frames (age reported)", "E3 admission on a held published frame (both inside the executor process)"]
    tp = P.TeamProcess(ctx, team, MemorySaver()); tp.start()
    store = Neo4jStore.from_env(); canvas = SharedCanvas(store, ns); log = HandoverLog(EventLog(store, ns))
    pri = M.priors(pack); fixtures = []
    for eid in ("guest_1", "table_c", "mug_1", "tray"):
        if eid not in canvas.g.entities and eid in pri:
            p = pri[eid]; canvas.g.add_entity(eid, p.get("type") or "object", p.get("label") or eid, [], {**(p.get("attrs") or {}), "source": "operator_fixture"})
            fixtures.append(f"registered {eid}")
    now = time.time()
    fx = ([("guest_1", "sitting_at", "table_b")] if a.task == "stand_at_guest_table" else
          [("mug_1", "on", "tray"), ("mug_1", "contents", "coffee"), ("guest_1", "sitting_at", "table_c")])
    if su.get("holding"):
        fx.append(("tray", "held_by", "g1"))
    if "table_c" not in canvas.g.entities and "table_c" in pri:
        p = pri["table_c"]; canvas.g.add_entity("table_c", p.get("type") or "table", p.get("label") or "table_c", [], {**(p.get("attrs") or {}), "source": "operator_fixture"})
    for s_, p_, o_ in fx:
        canvas.g.assert_fact(s_, p_, o_, now, observer="operator", source="operator_fixture", evidence=["harness_topcam setup"]); fixtures.append(f"{p_}({s_}, {o_})")
    if a.task == "stand_at_guest_table":
        if "table_b" not in canvas.g.entities and "table_b" in pri:
            p = pri["table_b"]; canvas.g.add_entity("table_b", p.get("type") or "table", p.get("label") or "table_b", [], {**(p.get("attrs") or {}), "source": "operator_fixture"})
        payload = H.make_payload(pack, a.task, {"person": "guest_1", "table": "table_b"}, known=set(canvas.g.entities) | set(canvas.g.regions))
    else:
        payload = H.make_payload(pack, "deliver_tray", {"cup": "mug_1", "person": "guest_1"}, known=set(canvas.g.entities) | set(canvas.g.regions))
    root = H.task_id_for("operator", a.task, payload["params"], ns)
    log.offer(root, a.task, "operator", recipient=None, required_capabilities=payload["required_skills"], refs=payload["refs"],
              evidence=[], causes=[], payload=payload, event_id=f"{root}:offer")
    t0 = time.time()
    box = {}
    def _run():
        try:
            box["tick"] = tp.tick()
        except Exception as ex:                         # noqa: BLE001
            box["tick"] = {"status": "error", "error": f"{type(ex).__name__}: {str(ex)[:300]}"}
    th = threading.Thread(target=_run, daemon=True); th.start()
    while th.is_alive():
        th.join(2.0)
        if a.scenario == "qwen" and any(c.get("refused") for c in http_calls):
            time.sleep(20)                              # let the graph record the refusal, then stop (no further paid call is possible)
            box.setdefault("tick", {"status": "stopped", "why": f"HTTP cap of {a.qwen_plans} OpenRouter requests reached"})
            break
    tick = box.get("tick")
    exe.stop_ev.set()
    j = [json.loads(l) for l in (out / "local" / "g1" / "team_journal.jsonl").read_text().splitlines() if l.strip()]
    route = [{"agent": x.get("agent"), "note": str(x.get("note"))[:240]} for x in j if x.get("kind") == "route"]
    fb = [{"id": x.get("id"), "where": x.get("where")} for x in j if x.get("kind") == "fallback"]
    preds = [{"step": (x.get("step") or {}).get("skill"), "ok": x.get("ok"), "p_success": x.get("p_success"), "frame_refused": (x.get("prediction") or {}).get("frame_refused"),
              "frame": (x.get("prediction") or {}).get("frame"), "frame_why": (x.get("prediction") or {}).get("frame_why"),
              "frame_strict": (x.get("prediction") or {}).get("frame_strict"), "reasons": [str(r)[:160] for r in x.get("reasons") or []]}
             for x in j if x.get("kind") == "prediction_check"]
    plans = [{"plan": x.get("plan"), "reasoning": str(x.get("reasoning"))[:400]} for x in j if x.get("kind") == "plan"]
    vetoes = [r["note"] for r in route if r["agent"] == "g1_safety" and r["note"].startswith("veto")]
    walk_cmds = [c for c in exe.cmds if c["skill"] in ("advance", "approach", "navigate_to", "carry")]
    from crossbot.robots.g1.top_camera import check_fresh
    from crossbot.agents.team.g1 import topview as TVm
    agree = []
    for name in ("top_view.json", "top_view_perceived.json"):
        pth = live / "g1" / name
        ob = json.loads(pth.read_text()) if pth.exists() else None
        agree.append({"file": name, "producer_check_fresh": check_fresh(ob, max_age_s=3600), "team_refusal": TVm.refusal(ob, 3600, producer_bound=False)})
    terminal = [x for x in j if x.get("kind") == "terminal_refusal"]
    gates = [{k: x.get(k) for k in ("step", "cited_frame", "cited_kind", "cited_age_s", "decision_latency_s", "live_frame", "live_age_s",
                                    "live_people_frame", "live_people_age_s", "cited_people_frame", "cited_people_age_s_at_decision", "why_no_live")}
             for x in j if x.get("kind") == "dispatch_gate"]
    decisions_lat = [{"kind": x.get("kind"), "latency_s": x.get("latency_s"), "cost": x.get("cost"),
                      "choice": (x.get("action") or [s.get("skill") for s in (x.get("plan") or [])])} for x in j if x.get("kind") in ("plan", "refresh_decision")]
    stances = [c["params"].get("stance") for c in exe.cmds if c["skill"] == "approach"]
    plan_calls = len([x for x in j if x.get("kind") == "plan"])
    exec_results = exe.results() if hasattr(exe, "results") else None
    rep = {"harness": "offline; stub executor (producer 1a27640 contract: latest + perceived + coverage; synthetic values) + " + ("REAL Qwen" if a.scenario == "qwen" else "scripted planner choices"),
           "scenario": a.scenario, "cited_max_age_s": lim.cited_max_age_s, "ns": ns, "task": root, "tick": tick, "wall_s": round(time.time() - t0, 1), "fixtures": fixtures,
           "plans": plans, "executor_cmds": exe.cmds, "route": route, "vetoes": vetoes, "prediction_checks": preds, "check_frame_calls": frames,
           "fallbacks": fb, "approach_pose_reads": reads, "coverage_answers": exe.cov, "terminal_refusal": terminal,
           "check_fresh_agreement_on_final_files": agree, "dispatch_gates": gates, "decision_latency": decisions_lat,
           "openrouter_http_calls": http_calls, "emulated_proposals": emulated + (["E4b frame ids not enumerated under ready.accepts (harness)"] if a.emulate_e4b else []), "executor": a.executor, "frames": a.frames if a.executor == "real" else None, "host": (a.host if a.executor == "real" else None), "prompt_when_stale": bool(a.prompt_when_stale), "frame_period_s": os.environ.get("CROSSBOT_HARNESS_FRAME_PERIOD_S"),
           "executor_results": [{k: r.get(k) for k in ("seq", "skill", "success", "failure_reason")} | {"ego": (r.get("measured") or {}).get("ego")} for r in (exec_results or [])],
           "executor_process": (exe.summary() if a.executor == "real" else None), "planner_log": getattr(ctx.planner, "log", None),
           "checks": {"no_fallback_image": all((p["frame"] is None) or (p["frame"].startswith(str(live / "g1" / "top"))) for p in preds),
                      "cosmos_frames": [p["frame"] for p in preds], "no_authored_pose": (not reads) and not any(f["id"] in ("G1-T2", "G1-T9") for f in fb),
                      "astar_path_used (G1-T1, labelled)": any(f["id"] == "G1-T1" for f in fb),
                      "dispatched": [c["skill"] for c in exe.cmds], "vetoes": vetoes,
                      "frame_refused_by_check": [p["step"] for p in preds if p.get("frame_refused")],
                      "approach_stances": stances, "coverage_requests": len(exe.cov), "terminal_refusal": bool(terminal), "plan_calls": plan_calls,
                      "task_status": (tick or {}).get("status") if isinstance(tick, dict) else str(tick)[:200]}}
    (out / "report.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps(rep["checks"], indent=1, default=str))


if __name__ == "__main__":
    main()
