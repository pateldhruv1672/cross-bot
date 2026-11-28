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
shared-memory fixtures for the deliver_tray preconditions (operator_fixture). Live skills: look_around, advance only."""
from __future__ import annotations
import argparse, hashlib, json, math, os, secrets, threading, time, traceback
from pathlib import Path


class StubExecutor(threading.Thread):
    def __init__(self, d: Path, pose, evidence_img: str):
        super().__init__(daemon=True)
        self.d, self.pose, self.ev = d, list(pose), evidence_img
        self.mode, self.n, self.stop_ev, self.done, self.cmds, self.frames = "ok", 0, threading.Event(), set(), [], []
        (d / "cmd").mkdir(parents=True, exist_ok=True); (d / "res").mkdir(exist_ok=True); (d / "top").mkdir(exist_ok=True)
        self.last_view = None
        self.new_frame(); self.publish()

    def new_frame(self):
        from PIL import Image, ImageDraw
        self.n += 1
        fid = f"f{self.n:05d}"
        p = self.d / "top" / f"{fid}_rgb.png"
        im = Image.new("RGB", (640, 480), (200, 196, 188)); dr = ImageDraw.Draw(im)
        dr.rectangle([0, 300, 640, 480], fill=(150, 140, 120)); dr.rectangle([520, 120, 640, 300], fill=(90, 90, 90))
        dr.text((10, 10), f"SYNTHETIC HARNESS FRAME {fid} (g1_top_cam stub): floor ahead, wall right", fill=(0, 0, 0))
        im.save(p)
        self.frames.append(fid)
        while len(self.frames) > 150:
            old = self.frames.pop(0); (self.d / "top" / f"{old}_rgb.png").unlink(missing_ok=True)
        x, y, yaw = self.pose[0], self.pose[1], self.pose[3]
        secs = [{"bearing_deg": b, "nearest_return_m": (3.4 if b == 0 else (1.1 if b == -90 else 2.2)),
                 "floor_observed_to_m": (2.6 if abs(b) <= 30 else (0.9 if abs(b) <= 60 else None)),
                 "bounded_by": ("depth: wall at 3.4 m" if b == 0 else "MID-360 return"), "points": 400} for b in range(-180, 180, 30)]
        t = time.time()
        self.last_view = {"status": "ok", "why": None, "frame_id": fid, "t_sim": round(self.n * 0.2, 2), "t_wall": t, "age_s": 0.0, "max_age_s": 0.5,
                          "pose_est": {"x": x, "y": y, "yaw_deg": yaw, "sigma_xy_m": 0.05, "sigma_yaw_deg": 1.0, "t_sim": self.n * 0.2, "source": "leg odometry (stub)"},
                          "provenance": {"camera": "harness stub", "simulator_truth_used": False}, "rgb": {"path": str(p), "frame_id": fid,
                          "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "t_wall": t}, "depth": {"path": None, "frame_id": fid},
                          "sectors": secs, "source": "HARNESS STUB (synthetic, not measured)"}

    def publish(self):
        if self.mode == "missing":
            tv = None
        elif self.mode == "stale":
            tv = dict(self.last_view, status="stale", why="no new frame for 0.9 s", sectors=None, age_s=time.time() - self.last_view["t_wall"])
        else:
            tv = dict(self.last_view, age_s=time.time() - self.last_view["t_wall"])
        rd = {"state": "idle", "skills": ["look_around", "advance"], "robot_pose_lab": self.pose, "pose_source": "harness_stub_odometry",
              "pose_estimate": {"sigma_xy_m": 0.05}, "loaded_motion": {"certified": False, "reason": "G1-L1 loaded motion not certified"},
              "entity_aliases": {}, "t_wall": time.time(), "top_view": tv, "stub": "harness_topcam (not an executor)"}
        tmp = self.d / "ready.tmp"; tmp.write_text(json.dumps(rd)); tmp.replace(self.d / "ready.json")

    def run(self):
        last = 0.0
        while not self.stop_ev.is_set():
            if time.time() - last > 0.2:
                if self.mode == "ok":
                    self.new_frame()
                self.publish(); last = time.time()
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
        else:
            return {**base, "success": False, "failure_reason": f"stub executor: {sk} not simulated"}
        return base


SCRIPTS = {
    "ok": [{"skill": "look_around", "params": {}}, {"skill": "advance", "params": {"bearing_deg": 0, "distance_m": 1.0}, "_cite": "right"}],
    "missing": [{"skill": "look_around", "params": {}, "_mode_after": "missing"}, {"skill": "advance", "params": {"bearing_deg": 0, "distance_m": 1.0}}],
    "stale": [{"skill": "look_around", "params": {}, "_mode_after": "stale"}, {"skill": "advance", "params": {"bearing_deg": 0, "distance_m": 1.0}}],
    "mismatch": [{"skill": "advance", "params": {"bearing_deg": 0, "distance_m": 1.0}, "_cite": "wrong"}],
    "rotated": [{"skill": "advance", "params": {"bearing_deg": 0, "distance_m": 1.0}, "_cite": "right", "_rotate_out": True}],
}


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
        cite = st.pop("_cite", None)
        if cite == "right" and cf:
            st["frame_id"] = cf["frame_id"]
        elif cite == "wrong":
            st["frame_id"] = "f-not-the-cited-one"
        if st.pop("_rotate_out", False) and cf:
            Path(cf["path"]).unlink(missing_ok=True)         # the producer's ring rotated the cited frame out
        mode = st.pop("_mode_after", None)
        if mode:
            self.exe.mode = mode; self.exe.publish()
        self.log.append({"key": key, "step": st, "cited": cf, "mode_after": mode})
        o = {"reasoning": "harness script", "plan": [st]}
        return o, json.dumps(o), 0.0


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--scenario", default="ok", choices=sorted(SCRIPTS) + ["qwen"])
    ap.add_argument("--pack", default="coffee_lab"); ap.add_argument("--qwen-plans", type=int, default=2)
    a = ap.parse_args(argv)
    out = Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    os.environ["CROSSBOT_TEAM_MODE"] = "team"; os.environ["CROSSBOT_G1_LIVE_SKILLS"] = "look_around,advance"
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
    exe = StubExecutor(live / "g1", [5.25, 7.0, 0.79, 180.0], str(ev)); exe.start()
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
    if a.scenario == "qwen":
        q = ctx.planner; n = {"plans": 0}; inner = q.ask_json
        def limited(prompt, key="plan", seed=None, _i=inner):
            (out / "prompts").mkdir(exist_ok=True)
            if key == "plan":
                n["plans"] += 1
                if n["plans"] > a.qwen_plans:
                    raise RuntimeError(f"harness stop after {a.qwen_plans} real Qwen plans")
            (out / "prompts" / f"{n['plans']:02d}_{key}.txt").write_text(prompt)
            return _i(prompt, key=key, seed=seed) if seed is not None else _i(prompt, key=key)
        q.ask_json = limited
    team = build_team(ctx)
    if a.scenario != "qwen":
        ctx.planner = ScriptedPlanner(out, exe, ctx, SCRIPTS[a.scenario])
    frames = []
    hook = ctx.extra["check_frame"]
    def hook_probe(state, _h=hook):
        r = _h(state); frames.append({"step": (state.get("step") or {}).get("skill"), "step_frame_id": (state.get("step") or {}).get("frame_id"),
                                      "cited": ctx.extra.get("g1_cited_frame"), "returned": r}); return r
    ctx.extra["check_frame"] = hook_probe
    tp = P.TeamProcess(ctx, team, MemorySaver()); tp.start()
    store = Neo4jStore.from_env(); canvas = SharedCanvas(store, ns); log = HandoverLog(EventLog(store, ns))
    pri = M.priors(pack); fixtures = []
    for eid in ("guest_1", "table_a", "mug_1", "tray"):
        if eid not in canvas.g.entities and eid in pri:
            p = pri[eid]; canvas.g.add_entity(eid, p.get("type") or "object", p.get("label") or eid, [], {**(p.get("attrs") or {}), "source": "operator_fixture"})
            fixtures.append(f"registered {eid}")
    now = time.time()
    for s_, p_, o_ in (("mug_1", "on", "tray"), ("mug_1", "contents", "coffee"), ("guest_1", "sitting_at", "table_a")):
        canvas.g.assert_fact(s_, p_, o_, now, observer="operator", source="operator_fixture", evidence=["harness_topcam setup"]); fixtures.append(f"{p_}({s_}, {o_})")
    payload = H.make_payload(pack, "deliver_tray", {"cup": "mug_1", "person": "guest_1"}, known=set(canvas.g.entities) | set(canvas.g.regions))
    root = H.task_id_for("operator", "deliver_tray", payload["params"], ns)
    log.offer(root, "deliver_tray", "operator", recipient=None, required_capabilities=payload["required_skills"], refs=payload["refs"],
              evidence=[], causes=[], payload=payload, event_id=f"{root}:offer")
    t0 = time.time()
    try:
        tick = tp.tick()
    finally:
        exe.stop_ev.set()
    j = [json.loads(l) for l in (out / "local" / "g1" / "team_journal.jsonl").read_text().splitlines() if l.strip()]
    route = [{"agent": x.get("agent"), "note": str(x.get("note"))[:240]} for x in j if x.get("kind") == "route"]
    fb = [{"id": x.get("id"), "where": x.get("where")} for x in j if x.get("kind") == "fallback"]
    preds = [{"step": (x.get("step") or {}).get("skill"), "ok": x.get("ok"), "p_success": x.get("p_success"),
              "frame": (x.get("prediction") or {}).get("frame"), "frame_why": (x.get("prediction") or {}).get("frame_why"),
              "frame_strict": (x.get("prediction") or {}).get("frame_strict"), "reasons": [str(r)[:160] for r in x.get("reasons") or []]}
             for x in j if x.get("kind") == "prediction_check"]
    plans = [{"plan": x.get("plan"), "reasoning": str(x.get("reasoning"))[:400]} for x in j if x.get("kind") == "plan"]
    vetoes = [r["note"] for r in route if r["agent"] == "g1_safety" and r["note"].startswith("veto")]
    walk_cmds = [c for c in exe.cmds if c["skill"] in ("advance", "approach", "navigate_to", "carry")]
    rep = {"harness": "offline; stub executor (producer contract fields, no people/tables) + " + ("REAL Qwen" if a.scenario == "qwen" else "scripted planner choices"),
           "scenario": a.scenario, "ns": ns, "task": root, "tick": tick, "wall_s": round(time.time() - t0, 1), "fixtures": fixtures,
           "plans": plans, "executor_cmds": exe.cmds, "route": route, "vetoes": vetoes, "prediction_checks": preds, "check_frame_calls": frames,
           "fallbacks": fb, "approach_pose_reads": reads,
           "checks": {"no_fallback_image": all((p["frame"] is None) or (p["frame"].startswith(str(live / "g1" / "top"))) for p in preds),
                      "cosmos_frames": [p["frame"] for p in preds], "no_authored_route": (not reads) and not any(c["params"].get("route") or c["params"].get("approach") for c in walk_cmds)
                      and not any(f["id"] in ("G1-T1", "G1-T2", "G1-T9") for f in fb),
                      "dispatched": [c["skill"] for c in exe.cmds], "vetoes": vetoes}}
    (out / "report.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps(rep["checks"], indent=1, default=str))


if __name__ == "__main__":
    main()
