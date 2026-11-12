"""Per-robot runtime: each robot runs its OWN loop (one OS process per robot) around its own LangGraph agent.

    tick:  refresh shared memory -> read handover events -> continue my active task (robot-local checkpoint)
           -> or pick an offered task I can do (resume check) -> claim -> re-verify preconditions in memory
           -> accept | release (stale: ask for fresh evidence) | reject (unsafe/invalid) -> plan + act with my agent
           -> verify success in memory -> complete with evidence -> offer follow-on work I produced (kind.emits)
           -> otherwise my standing duty (e.g. continuous exploration).

Nothing outside the robot decides what it does: there is no fleet planner, allocator or sequencer. Shared state is only
the memory canvas (object/event memory + map, Neo4j) and the handover log (crossbot.memory.events.EventLog).
Robot-local, never shared: cursor, processed events, active task + step checkpoint, agent history (state_dir/<robot>).
"""
from __future__ import annotations
import argparse, json, os, random, signal, sys, time, traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..agent.graph import RobotAgent
from ..core.capability import skill_gaps
from ..core.envpack import load_envpack
from ..core.resume import load_resumes
from ..memory.canvas import SharedCanvas
from ..memory.graph import MemoryGraph
from ..robots.manifests import manifest_for
from ..skills.catalog import load_catalog
from ..skills.registry import load_registry
from ..tasks import handover as H

OBSERVE_SKILLS = {"survey", "inspect", "explore_frontier"}
SPATIAL = ("reach", "near")
TERMINAL = {"completed", "failed", "cancelled", "expired", "rejected"}


class LocalState:
    """Robot-local checkpoint (JSON, atomic replace). Never written to the shared store."""
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.d: Dict[str, Any] = {"cursor": 0, "processed": [], "active": None, "duty_last": {}, "releases": {},
                                  "first_seen": {}, "waiting": {}, "runs": 0}
        if self.path.exists():
            self.d.update(json.loads(self.path.read_text()))

    def save(self):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.d, default=str))
        os.replace(tmp, self.path)

    def seen(self, event_id: str) -> bool:
        return event_id in set(self.d["processed"])

    def mark(self, event_id: str):
        self.d["processed"] = (self.d["processed"] + [event_id])[-5000:]


class PinnedPlanner:
    """This robot's deterministic stand-in for its LLM planner: returns its own queued actions one per call."""
    def __init__(self):
        self.q: List[Dict[str, Any]] = []
        self.calls = 0

    def json(self, prompt: str, images=None, kind: str = "") -> Dict[str, Any]:
        self.calls += 1
        return {"plan": [self.q.pop(0)] if self.q else [], "ledger_updates": []}


class ObservingBody:
    """Wraps the robot's body: after an observation skill it writes what the robot saw to the shared canvas with the
    current time (re-observation refreshes freshness), as the robot's own perception output."""
    def __init__(self, body, robot: str, canvas: SharedCanvas, clock=time.time):
        self.b, self.r, self.canvas, self.clock = body, robot, canvas, clock

    def observe(self):
        return self.b.observe()

    def execute(self, step):
        out = self.b.execute(step)
        if out.get("success") and (step.get("action") in OBSERVE_SKILLS):
            t = self.clock()
            for e in out.get("entities", []):
                self.canvas.g.add_entity(**e)
            for f in out.get("seen_facts", []) or out.get("facts", []):
                self.canvas.g.assert_fact(f["subject"], f["predicate"], f["obj"], t, observer=self.r, source="perception",
                                          evidence=list(out.get("evidence", [])))
        return out


class RobotRuntime:
    def __init__(self, robot: str, pack, log, canvas: SharedCanvas, body, *, llm=None, resumes=None, catalog=None, registry=None,
                 state_dir="runs/arch_rt/local", clock=time.time, say=None, retriever_factory=None, claim_jitter_s: float = 0.3):
        self.me, self.pack, self.log, self.canvas = robot, (load_envpack(pack) if isinstance(pack, str) else pack), log, canvas
        self.catalog = catalog or load_catalog()
        self.registry = registry or load_registry(self.pack.registry)
        self.resume = (resumes or load_resumes())[robot]
        self.manifest = manifest_for(self.resume, self.registry, self.catalog)
        self.clock = clock
        self.state = LocalState(Path(state_dir) / robot / "state.json")
        self.journal = Path(state_dir) / robot / "journal.jsonl"
        self.say = say or (lambda *a: None)
        self.pinned = PinnedPlanner()
        self.llm = llm
        rf = retriever_factory or (lambda: None)
        local = MemoryGraph()
        b = ObservingBody(body, robot, canvas, clock)
        self.agent = RobotAgent(self.manifest, b, canvas, self.pinned, retriever=rf(), local=local, analyze_with_vlm=False, clock=clock)
        self.llm_agent = RobotAgent(self.manifest, b, canvas, llm, retriever=rf(), local=local, analyze_with_vlm=False, clock=clock) if llm else None
        self.caps = sorted(s for s in self.catalog.skills if not skill_gaps(self.resume, s, self.catalog, self.registry))
        self.jitter = claim_jitter_s

    # ---------------- bookkeeping ----------------
    def note(self, event_type: str, **kw):
        rec = {"t": round(self.clock(), 3), "robot": self.me, "kind": event_type, **kw}
        with open(self.journal, "a") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")
        self.say(f"[{self.me}] {event_type} " + json.dumps({k: v for k, v in kw.items() if k in ('task', 'reason', 'skill', 'status')}, default=str))

    def refresh(self):
        self.canvas.g.reload()
        if self.canvas.store is not None:
            self.canvas.ledger = self.canvas.store.load_ledger(self.canvas.ns)

    def preferred(self, k) -> bool:
        return not k.prefer or self.me in k.prefer or self.resume.embodiment_class in k.prefer

    def gaps_for(self, k, params) -> List[str]:
        attrs = lambda eid: dict(getattr(self.canvas.g.entities.get(eid), "attrs", {}) or {})
        out = []
        for s in k.required_skills:
            out += skill_gaps(self.resume, s, self.catalog, self.registry)
        for step in k.recipe:
            sp = self.catalog.get(step.skill)
            p = {kk: vv for kk, vv in H.subst(step.params, params).items() if not H.unbound(vv)}
            from ..core.capability import param_gaps
            out += param_gaps(self.resume, sp, p, attrs)
        return sorted(set(out))

    # ---------------- startup ----------------
    def start(self):
        self.state.d["runs"] += 1; self.state.save()
        self.agent.observe({})
        self.log.publish("robot_online", self.me, payload={"skills": self.caps, "embodiment": self.resume.embodiment_class,
                                                            "restart": self.state.d["runs"] > 1},
                         event_id=f"online:{self.me}:{self.state.d['runs']}:{os.getpid()}")
        self.note("online", restart=self.state.d["runs"] > 1, caps=self.caps)
        self.recover()

    def recover(self):
        """After a restart: trust the store, not memory of the process. Continue my claimed task if my token is still
        current; adopt a claim the store says is mine even if my local file was lost; otherwise forget it."""
        act = self.state.d.get("active")
        mine = [t for t in self.log.tasks(agent=self.me, statuses=["claimed", "accepted", "in_progress"]) if t.get("claimed_by") == self.me]
        if act:
            t = self.log.get(act["task"])
            if not t or t.get("claimed_by") != self.me or t.get("claim_token") != act["token"] or t.get("status") in TERMINAL:
                if t and t.get("status") == "completed" and t.get("claimed_by") == self.me:
                    self.note("recover_emit", task=act["task"]); self.emit_followons(act); self.state.d["active"] = None
                else:
                    self.note("recover_drop", task=act["task"], status=t and t.get("status"), reason="claim no longer mine")
                    self.state.d["active"] = None
                self.state.save()
            else:
                self.note("recover_continue", task=act["task"], step=act.get("step", 0), status=t.get("status"))
                if t.get("status") == "claimed":
                    act["phase"] = "reverify"; self.state.save()
        elif mine:
            t = mine[0]
            self.note("recover_adopt", task=t["task_id"], status=t["status"], reason="store says the claim is mine; local checkpoint lost")
            self.state.d["active"] = {"task": t["task_id"], "token": t["claim_token"], "kind": t["payload"]["kind"], "env": t["payload"]["params"],
                                      "payload": t["payload"], "step": None, "phase": "reverify"}
            self.state.save()

    # ---------------- main loop ----------------
    def tick(self) -> str:
        self.refresh()
        self.read_events()
        if self.state.d.get("active"):
            self.work(); return "task"
        t = self.pick()
        if t is not None:
            return "task" if self.take(t) else "idle"
        return "duty" if self.duty() else "idle"

    def read_events(self):
        evs = self.log.poll(self.me, self.caps, after_seq=self.state.d["cursor"], limit=200)
        for e in evs:
            self.state.d["cursor"] = max(self.state.d["cursor"], int(e.get("seq") or 0))
            eid = e.get("event_id") or e.get("id")
            if self.state.seen(eid):
                continue                                             # at-least-once delivery: dedupe by event id
            self.state.mark(eid)
            if e.get("producer") != self.me and e.get("created_by") == self.me and e.get("kind") in ("reject", "fail", "expire", "release", "lease_expired"):
                self.note("my_offer_" + e["kind"], task=e.get("task_id"), reason=e.get("reason"), by=e.get("producer"))
            if e.get("kind") == "complete" and e.get("task_id") in self.state.d["waiting"]:
                self.note("evidence_arrived", task=self.state.d["waiting"].pop(e["task_id"]))
        self.state.save()

    def pick(self) -> Optional[Dict[str, Any]]:
        now = time.time()
        best = []
        for t in self.log.tasks(statuses=["offered"]):
            tid, p = t["task_id"], t.get("payload") or {}
            if t.get("recipient") not in (None, "", self.me) or self.me in (t.get("rejected_by") or []):
                continue
            if H.validate_payload(self.pack, p, self.canvas.g.entities):
                continue
            k = self.pack.handovers[p["kind"]]
            if self.gaps_for(k, p["params"]):
                continue
            first = self.state.d["first_seen"].setdefault(tid, now)
            if not self.preferred(k) and now - first < k.defer_s:
                continue
            if tid in self.state.d["waiting"].values() and now - self.state.d["first_seen"].get("w:" + tid, 0) < 30:
                continue
            best.append((0 if self.preferred(k) else 1, float(t.get("created_at") or 0), t))
        self.state.save()
        if not best:
            return None
        best.sort(key=lambda x: x[:2])
        return best[0][2]

    def take(self, t) -> bool:
        p = t["payload"]; k = self.pack.handovers[p["kind"]]
        time.sleep(random.uniform(0, self.jitter))
        token = self.log.claim(t["task_id"], self.me, self.caps, k.lease_s)
        if not token:
            return False
        prev = t.get("claimed_by")
        self.state.d["active"] = {"task": t["task_id"], "token": token, "kind": p["kind"], "env": dict(p["params"]), "payload": p,
                                  "step": None, "phase": "reverify", "takeover_from": prev}
        self.state.save()
        self.note("claimed", task=t["task_id"], kind=p["kind"])
        self.work()
        return True

    # ---------------- my active task ----------------
    def work(self):
        a = self.state.d["active"]; k = self.pack.handovers[a["kind"]]
        try:
            if a["phase"] == "reverify":
                self.reverify(a, k)
            if self.state.d.get("active") and self.state.d["active"]["phase"] in ("accepted", "running"):
                self.execute(self.state.d["active"], k)
            if self.state.d.get("active") and self.state.d["active"]["phase"] == "completed":
                self.emit_followons(self.state.d["active"]); self.state.d["active"] = None; self.state.save()
        except self.log.Refused as e:                       # store refused a transition: my claim is gone (lease, takeover)
            self.note("refused", task=a["task"], reason=str(e)); self.state.d["active"] = None; self.state.save()

    def reverify(self, a, k):
        res = H.check_atoms(self.canvas.g, k.preconditions, a["env"], time.time(), k.freshness_s)
        if res.ok:
            self.log.ack(a["task"], self.me, a["token"], payload={"preconditions_checked": res.checked, "env": res.env, "checked_at": time.time(),
                                                                 "takeover_from": a.get("takeover_from")},
                         lease_s=k.lease_s, event_id=f"{a['task']}:ack:{self.me}:{a['token']}")
            a.update(env=res.env, phase="accepted", step=a.get("step") or 0)
            self.state.save(); self.note("accepted", task=a["task"], checked=res.checked)
            return
        n = self.state.d["releases"].get(a["task"], 0) + 1
        self.state.d["releases"][a["task"]] = n
        why = "; ".join(res.missing + res.stale)
        unsafe = [m for m in res.missing if m.startswith("memory still has")]
        if unsafe or n > 3:
            self.log.reject(a["task"], self.me, ("unsafe: " if unsafe else f"preconditions unmet after {n} checks: ") + why, token=a["token"],
                            event_id=f"{a['task']}:reject:{self.me}")
            self.note("rejected", task=a["task"], reason=why)
        else:
            if res.stale and not res.missing:
                for e in k.on_stale:                          # ask for fresh evidence; whoever can provide it will
                    params = H.subst(e.params, res.env)
                    tid = H.task_id_for(self.me, e.kind, params, a["task"] + f":{n}")
                    self.offer(tid, e.kind, params, evidence=[], cause=a["task"])
                    self.state.d["waiting"][tid] = a["task"]; self.state.d["first_seen"]["w:" + a["task"]] = time.time()
            self.log.release(a["task"], self.me, a["token"], ("stale: " if res.stale else "not yet: ") + why, event_id=f"{a['task']}:release:{self.me}:{n}")
            self.note("released", task=a["task"], reason=why)
        self.state.d["active"] = None; self.state.save()

    def prereqs(self, skill: str, params: Dict[str, Any]) -> List[Dict[str, Any]]:
        if not self.resume.mobile:
            return []
        spec = self.catalog.get(skill)
        tgt = next((params.get(c.b) for c in spec.pre if c.pred in SPATIAL and c.a == "self" and c.b in params), None)
        if tgt is None or skill in ("navigate_to", "carry"):
            return []
        near = self.canvas.g.current(self.me, "near")
        return [] if (near is not None and near.obj == tgt) else [{"action": "navigate_to", "target": tgt, "args": {}}]

    def act(self, a, skill: str, params: Dict[str, Any]) -> Dict[str, Any]:
        fp = self.catalog.get(skill).first_param()
        in_args = fp is None or isinstance(params.get(fp), list)
        main = {"action": skill, "target": None if in_args else params.get(fp), "args": {k: v for k, v in params.items() if in_args or k != fp}}
        seq = self.prereqs(skill, params) + [main]
        label = f"{a['kind']}/{skill}"
        if self.llm_agent is not None:
            goal = (f"Handover task {a['task']} ({a['kind']}). Do exactly: action \"{skill}\" with target \"{main['target']}\" and args "
                    f"{json.dumps(main['args'])}." + (" First: " + ", ".join(f"{x['action']}({x['target']})" for x in seq[:-1]) + "." if len(seq) > 1 else "")
                    + " When it has succeeded (see history), return an empty plan.")
            try:
                out = self.llm_agent.run(goal, task_id=a["task"], max_steps=len(seq) + 2)
                self.refresh()
                if H.effects_hold(self.canvas.g, self.catalog, skill, params, self.me)[0]:
                    return {"agent": "llm", "history": out.get("history", [])}
                self.note("llm_fallback", task=a["task"], skill=skill, reason="effects not verified after the LLM plan")
            except Exception as e:
                self.note("llm_fallback", task=a["task"], skill=skill, reason=f"{type(e).__name__}: {str(e)[:200]}")
        self.pinned.q = [{"step": i + 1, **x} for i, x in enumerate(seq)]
        out = self.agent.run(f"{label}: " + "; ".join(f"{x['action']}({x['target']})" for x in seq), task_id=a["task"], max_steps=len(seq) + 1)
        return {"agent": "pinned", "history": out.get("history", [])}

    def execute(self, a, k):
        if a["phase"] == "accepted":
            self.log.progress(a["task"], self.me, a["token"], payload={"phase": "started"}, lease_s=k.lease_s, event_id=f"{a['task']}:start:{self.me}:{a['token']}")
            a["phase"] = "running"; self.state.save()
        for i in range(a.get("step") or 0, len(k.recipe)):
            st = k.recipe[i]
            skill, params = self.catalog.canonical(st.skill), H.subst(st.params, a["env"])
            ok, why = False, ""
            for attempt in range(2):
                r = self.act(a, skill, params)
                self.refresh()
                ok, ev, missing = H.effects_hold(self.canvas.g, self.catalog, skill, params, self.me)
                fails = [h.get("failure_reason") for h in r["history"] if not h.get("success")]
                why = "; ".join(missing + [f for f in fails if f])
                self.note("step", task=a["task"], i=i, skill=skill, params=params, ok=ok, agent=r["agent"], reason=why[:300], evidence=ev)
                if ok:
                    break
            if not ok:
                self.log.fail(a["task"], self.me, a["token"], f"step {i} {skill}{params}: {why}"[:500], event_id=f"{a['task']}:fail:{self.me}")
                self.note("failed", task=a["task"], reason=why); self.state.d["active"] = None; self.state.save()
                return
            a["step"] = i + 1; self.state.save()                             # robot-local step checkpoint
            self.log.progress(a["task"], self.me, a["token"], payload={"step": i + 1, "of": len(k.recipe), "skill": skill},
                              lease_s=k.lease_s, event_id=f"{a['task']}:step{i + 1}:{self.me}:{a['token']}")
        res = H.check_atoms(self.canvas.g, k.success, a["env"], time.time(), k.freshness_s)
        if not res.ok:
            self.log.fail(a["task"], self.me, a["token"], "success not verified in memory: " + "; ".join(res.missing + res.stale),
                          event_id=f"{a['task']}:fail:{self.me}")
            self.note("failed", task=a["task"], reason=res.missing + res.stale); self.state.d["active"] = None; self.state.save()
            return
        ev = sorted({fid for c in res.checked for fid in c["fact_ids"][:1]})
        self.log.complete(a["task"], self.me, a["token"], outcome={"success": res.checked, "env": res.env}, evidence=ev,
                          event_id=f"{a['task']}:complete:{self.me}")
        a.update(phase="completed", env=res.env); self.state.save()
        self.note("completed", task=a["task"], evidence=ev)

    def offer(self, tid: str, kind: str, params: Dict[str, Any], evidence: List[str], cause: Optional[str]):
        payload = H.make_payload(self.pack, kind, params)
        self.log.offer(tid, kind, self.me, recipient=None, required_capabilities=payload["required_skills"], refs=payload["refs"],
                       evidence=evidence, causes=[cause] if cause else [], payload=payload, event_id=f"{tid}:offer")
        self.note("offered", task=tid, kind=kind, cause=cause)

    def emit_followons(self, a):
        k = self.pack.handovers[a["kind"]]
        for e in k.emits:
            res = H.check_atoms(self.canvas.g, e.when, a["env"], time.time())
            if not res.ok:
                self.note("emit_skipped", task=a["task"], kind=e.kind, reason=res.missing); continue
            params = H.subst(e.params, res.env)
            ev = sorted({fid for c in res.checked for fid in c["fact_ids"][:1]})
            if e.offer:
                self.offer(H.task_id_for(self.me, e.kind, params, a["task"]), e.kind, params, ev, a["task"])
            else:
                self.log.publish(e.kind, self.me, refs=[v for v in params.values() if isinstance(v, str)], evidence=ev, causes=[a["task"]],
                                 payload={"params": params}, event_id=f"{a['task']}:{e.kind}", task_id=a["task"])
                self.note("published", task=a["task"], kind=e.kind)

    # ---------------- standing duty ----------------
    def duty(self) -> bool:
        now = time.time()
        for i, d in enumerate(self.pack.duties):
            if d.prefer and self.me not in d.prefer and self.resume.embodiment_class not in d.prefer:
                continue
            if skill_gaps(self.resume, d.skill, self.catalog, self.registry):
                continue
            if now - self.state.d["duty_last"].get(str(i), 0) < d.every_s:
                continue
            self.state.d["duty_last"][str(i)] = now; self.state.save()
            r = self.act({"task": f"duty:{self.me}:{i}", "kind": "duty"}, self.catalog.canonical(d.skill), d.params)
            okk = all(h.get("success") for h in r["history"]) and bool(r["history"])
            self.log.publish("duty_done" if okk else "duty_failed", self.me, payload={"skill": d.skill, "params": d.params},
                             event_id=f"duty:{self.me}:{i}:{int(now)}")
            self.note("duty", skill=d.skill, ok=okk)
            return True
        return False


# ---------------- process entry ----------------
def main(argv=None):
    ap = argparse.ArgumentParser(description="One robot's own runtime process")
    ap.add_argument("--robot", required=True); ap.add_argument("--pack", required=True); ap.add_argument("--ns", required=True)
    ap.add_argument("--world", required=True, help="host:port of the body backend service (symbolic world or physics bridge)")
    ap.add_argument("--state-dir", required=True); ap.add_argument("--agents", choices=["pinned", "llm"], default="pinned")
    ap.add_argument("--tick-s", type=float, default=1.0); ap.add_argument("--max-s", type=float, default=900)
    a = ap.parse_args(argv)
    from ..memory.store_neo4j import Neo4jStore
    from ..memory.events import EventLog
    from .world_service import WorldClient
    from .logclient import HandoverLog
    store = Neo4jStore.from_env()
    canvas = SharedCanvas(store, a.ns)
    host, port = a.world.rsplit(":", 1)
    body = WorldClient((host, int(port)), os.environ["CROSSBOT_WORLD_KEY"].encode(), a.robot)
    llm = None
    if a.agents == "llm":
        from ..vlm import OpenAICompatibleVLM
        llm = OpenAICompatibleVLM.from_env() if hasattr(OpenAICompatibleVLM, "from_env") else OpenAICompatibleVLM()
    from ..tasks.executor import _RecentRetriever
    pack = load_envpack(a.pack)
    validator = lambda kind, payload, refs: ("; ".join(H.validate_payload(pack, payload)) or None) if payload.get("schema") else None
    rt = RobotRuntime(a.robot, pack, HandoverLog(EventLog(store, a.ns, validator=validator)), canvas, body, llm=llm, state_dir=a.state_dir,
                      say=lambda s: print(s, flush=True), retriever_factory=_RecentRetriever)
    stop = {"v": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(v=True))
    rt.start()
    t0 = time.time()
    while not stop["v"] and time.time() - t0 < a.max_s:
        try:
            if rt.tick() == "idle":
                time.sleep(a.tick_s)
        except Exception as e:                              # a robot's own error never stops the others; keep going
            rt.note("error", reason=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-1500:]); time.sleep(a.tick_s)
    rt.note("offline")


if __name__ == "__main__":
    main()
