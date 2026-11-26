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
import argparse, json, math, os, random, signal, sys, time, traceback
from pathlib import Path
from types import SimpleNamespace
import uuid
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
from ..agent.actuation import call_stop
from .readiness import require_backend, BackendNotReady, session_dispatch_problem
from ..memory.filters import MemoryFilter
from ..memory.view import filtered_view

OBSERVE_SKILLS = {"survey", "inspect", "explore_frontier"}
SPATIAL = ("reach", "near")
TERMINAL = {"completed", "failed", "cancelled", "expired", "rejected"}


class LocalState:
    """Robot-local checkpoint (JSON, atomic replace). Never written to the shared store."""
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.d: Dict[str, Any] = {"cursor": 0, "processed": [], "active": None, "duty_last": {}, "releases": {},
                                  "first_seen": {}, "waiting": {}, "runs": 0, "actions": {}}
        if self.path.exists():
            self.d.update(json.loads(self.path.read_text()))

    def save(self):
        tmp = self.path.with_suffix(".tmp")
        with open(tmp, "w") as f:
            f.write(json.dumps(self.d, default=str)); f.flush(); os.fsync(f.fileno())
        os.replace(tmp, self.path)
        fd = os.open(self.path.parent, os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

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


class LeaseLost(Exception):
    pass


class GuardedBody:
    """The robot's single actuator gateway.
    * before every command: the runtime's gate() renews the task lease; if the store refuses (lease lost, task taken
      over or cancelled) the command is NOT sent and the agent sees a failed step (safe stop);
    * write-ahead action journal (robot-local): intent is durable before the command, outcome after it, so a crash in
      between leaves an explicit 'dispatched' record that recovery must reconcile from body + memory state;
    * after observation skills, what the robot saw is written to the shared canvas with the current time (freshness)."""
    STOP_ACK_TIMEOUT_S = 1.0               # inside the runtime's 3 s lease margin (Fence) like the ActuatorGate's own stop

    def __init__(self, body, robot: str, canvas: SharedCanvas, state: "LocalState", clock=time.time):
        self.b, self.r, self.canvas, self.state, self.clock = body, robot, canvas, state, clock
        self.gate = lambda step: None          # set by the runtime: raises LeaseLost to block a command
        self.context = None                    # (task, step index) of the active recipe step, or None (duty)
        self.last_stop: Optional[Dict[str, Any]] = None

    def observe(self):
        return self.b.observe()

    def sensor_now(self) -> Optional[float]:
        """The adapter's sensor-clock reading (backend.now()), or None when it has none or it is not finite. Never the
        runtime clock: evidence stamps are in the adapter's clock."""
        fn = getattr(self.b, "now", None)
        if not callable(fn):
            return None
        try:
            v = float(fn())
        except Exception:
            return None
        return v if math.isfinite(v) else None

    def observe_full(self) -> Dict[str, Any]:
        f = getattr(self.b, "observe_full", None)
        obs = f() if f else self.b.observe()
        self.ingest(obs, obs.get("facts", []))
        return obs

    def ingest(self, obs: Dict[str, Any], facts, extra_evidence=()) -> int:
        """Write a backend observation to shared memory with the BACKEND's provenance, never relabelled.
        * privileged backends (simulator state): source is always 'privileged_sim', whatever the observation says; time is
          the runtime receipt clock only if the contract declares stamp_policy='receipt_clock' (labelled), else its stamp.
        * other backends: every fact needs a source and a measurement stamp (fact-level or observation-level, adapter clock
          already mapped to unix time); otherwise nothing is written and the refusal is recorded."""
        contract = dict(getattr(self.b, "contract", {}) or {})
        privileged = bool(contract.get("privileged"))
        written, refused = 0, []
        for e in obs.get("entities", []):               # per-entity measurement fields (stamp, measured) are not graph attributes
            self.canvas.g.add_entity(**{k: e[k] for k in ("id", "type", "label", "aliases", "attrs") if k in e})
        for x in facts:
            src = x.get("source") or obs.get("source")
            stamp = x.get("stamp", obs.get("stamp"))
            prov = x.get("provenance") or obs.get("provenance")
            if privileged:
                src = "privileged_sim"
                if contract.get("stamp_policy") == "receipt_clock":
                    stamp, prov = self.clock(), f"receipt_clock; {prov or contract.get('backend', 'privileged backend')}"
            if not src or stamp is None or not prov:
                refused.append(x.get("predicate")); continue
            try:
                stamp = float(stamp)
            except (TypeError, ValueError):
                stamp = float("nan")
            if not math.isfinite(stamp):                      # malformed stamp: refuse the fact, never raise out of observe_full
                refused.append(x.get("predicate")); continue
            ev = [f"provenance:{prov}"] + list(extra_evidence)
            self.canvas.g.assert_fact(x["subject"], x["predicate"], x["obj"], float(stamp), observer=x.get("observer") or obs.get("observer") or self.r,
                                      source=src, evidence=ev)
            written += 1
        if refused:
            self.state.d.setdefault("refused_observations", []).append({"t": self.clock(), "n": len(refused),
                                                                         "reason": "missing source, stamp or provenance"})
            self.state.save()
        return written

    # ---- stop: ONE rule, main's crossbot.agent.actuation (stop_status / stop_acknowledged / call_stop) ----
    def safe_stop(self):
        """The backend's RAW stop answer (prefers safe_stop(), falls back to stop()), unchanged, so the ActuatorGate's
        call_stop() reads acknowledged / quiescent / speed itself and applies its own timeout."""
        fn = getattr(self.b, "safe_stop", None)
        if not callable(fn):
            fn = getattr(self.b, "stop", None)
        if not callable(fn):
            return {"acknowledged": False, "reason": "backend has no safe_stop()/stop()"}
        return fn()

    def stop_status(self, reason: str, timeout_s: Optional[float] = None) -> Dict[str, Any]:
        """Stop the backend directly with a bounded wait and record the canonical reading. A hanging, raising or
        non-acknowledging backend is NOT acknowledged (never blocks the robot loop)."""
        st = call_stop(self.b, self.STOP_ACK_TIMEOUT_S if timeout_s is None else timeout_s)
        self.last_stop = {"acked": bool(st["acked"]), "quiescent": st["quiescent"], "detail": st["detail"],
                          "method": st.get("method"), "reason": reason, "t": self.clock()}
        self.state.d["last_safe_stop"] = self.last_stop; self.state.save()
        return self.last_stop

    def stop(self) -> bool:
        return self.stop_status("stop()")["acked"]

    def execute(self, step):
        try:
            self.gate(step)
        except LeaseLost as e:
            st = self.stop_status(f"lease lost before {step.get('action')}: {e}")
            return {"success": False, "failure_reason": f"not executed: {e}; stop {'acknowledged' if st['acked'] else 'NOT acknowledged'}",
                    "facts": [], "entities": [], "evidence": [], "not_executed": True, "stop_acked": st["acked"]}
        cmd = step.get("_cmd") if isinstance(step.get("_cmd"), dict) else {}
        aid = None
        if self.context is not None:
            sensor_t = self.sensor_now()                     # adapter sensor clock at dispatch: the reconcile boundary
            aid = f"{self.context[0]}:{self.context[1]}:{len(self.state.d['actions'])}"
            self.state.d["actions"][aid] = {"task": self.context[0], "step": self.context[1], "action": step.get("action"),
                                            "target": step.get("target"), "args": step.get("args") or {}, "status": "dispatched",
                                            "cmd_id": cmd.get("cmd_id"), "sensor_t": sensor_t, "t": self.clock()}
            self.state.save()                                  # durable BEFORE the actuator moves
        out = self.b.execute(step)
        if aid is not None:
            self.state.d["actions"][aid].update(status="succeeded" if out.get("success") else "failed",
                                                reason=out.get("failure_reason"))
            self.state.save()
        if out.get("success") and (step.get("action") in OBSERVE_SKILLS):
            self.ingest(out, out.get("seen_facts", []) or out.get("facts", []), extra_evidence=list(out.get("evidence", [])))
        return out


def _clock_name(v) -> Optional[str]:
    return v if isinstance(v, str) and v.strip() else None


def _callable_or_none(v):
    return v if callable(v) else None


class RobotRuntime:
    def __init__(self, robot: str, pack, log, canvas: SharedCanvas, body, *, llm=None, resumes=None, catalog=None, registry=None,
                 state_dir="runs/arch_rt/local", clock=time.time, say=None, retriever_factory=None, claim_jitter_s: float = 0.3,
                 execution_mode: str = "deployment", fallback=None, step_timeout_s: float = 120.0, min_confidence: float = 0.5,
                 agent_checkpoints: bool = True, continuation: str = "restart",
                 allocation=None, allocation_options: Optional[Dict[str, Any]] = None, planning: str = "recipe", planner=None):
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
        if planning not in ("recipe", "goal"):
            raise ValueError("planning must be recipe or goal")
        self.planning = planning                  # recipe: pack recipe steps (baseline); goal: the robot's model plans the steps
        if planning == "goal" and planner is None:
            from .task_planner import CosmosClient
            planner = CosmosClient()
        self.planner = planner
        if planning == "recipe":                  # baseline mode: attach the labelled scripted recipes kept outside the pack
            bfile = Path(__file__).resolve().parents[2] / "envs" / str(getattr(self.pack, "name", "")) / "baselines" / "scripted_recipes.yaml"
            if bfile.exists():
                import yaml
                from ..core.envpack import RecipeStep
                for kname, steps in (yaml.safe_load(bfile.read_text(encoding="utf-8")) or {}).items():
                    k_ = self.pack.handovers.get(kname)
                    if k_ is not None and not k_.recipe:
                        k_.recipe = [RecipeStep(**s) for s in steps.get("recipe", [])]
        # Planner memory retrieval defaults to query-relevant GraphRAG over the runtime's filtered memory view (agentic
        # e2e C3: RecentRetriever, the k newest facts, reached recall@10 0.0 for current-location queries). Protocol
        # harnesses that want RecentRetriever pass it explicitly.
        rf = retriever_factory or planning_retriever("graphrag")
        local = MemoryGraph()
        b = self.body = GuardedBody(body, robot, canvas, self.state, clock)
        # Memory evidence admitted for decisions that ALLOW actuation (crossbot/memory/view.py): deployment reads only
        # measured sources (MemoryFilter.deployment(): no privileged_sim, layout or unknown); privileged_evaluation is the
        # labelled protocol-test mode whose world facts ARE privileged_sim, so it explicitly admits everything.
        if execution_mode not in ("deployment", "privileged_evaluation"):
            raise ValueError("execution_mode must be deployment or privileged_evaluation")
        self.memory_filter = MemoryFilter.deployment() if execution_mode == "deployment" else MemoryFilter.including_privileged()
        self.agent = RobotAgent(self.manifest, b, canvas, self.pinned, retriever=rf(), local=local, analyze_with_vlm=False, clock=clock,
                                memory_filter=self.memory_filter)
        self.llm_agent = RobotAgent(self.manifest, b, canvas, llm, retriever=rf(), local=local, analyze_with_vlm=False, clock=clock,
                                    memory_filter=self.memory_filter) if llm else None
        # Durable LangGraph checkpoints (#11): robot-local SQLite next to state.json. A thread is one attempt at one
        # step (robot | task | claim token | step | agent), so a restart mid-step continues that attempt's retry /
        # escalation state while a new claim or a new step still starts fresh (task semantics unchanged).
        self.checkpointer = None
        if agent_checkpoints:
            from ..agent.graph import open_checkpointer
            self.checkpointer = open_checkpointer(Path(state_dir) / robot / "agent_checkpoints.sqlite")
            self.agent.checkpointer = self.checkpointer
            if self.llm_agent is not None:
                self.llm_agent.checkpointer = self.checkpointer
        self.caps = sorted(s for s in self.catalog.skills if not skill_gaps(self.resume, s, self.catalog, self.registry))
        self.jitter = claim_jitter_s
        if execution_mode not in ("deployment", "privileged_evaluation"):
            raise ValueError("execution_mode must be deployment or privileged_evaluation")
        if execution_mode == "deployment" and bool(getattr(body, "contract", {}).get("privileged")):
            raise ValueError("deployment runtime refuses a privileged simulator backend (ground-truth state); "
                             "use privileged_evaluation only for labelled protocol tests")
        self.execution_mode = execution_mode
        import threading
        self._wake = threading.Event()
        self.fallback, self.step_timeout_s, self.min_confidence = fallback, step_timeout_s, min_confidence
        from .continuation import POLICIES
        if continuation not in POLICIES:                      # S7 continuation policy; "restart" is main's behaviour
            raise ValueError(f"continuation must be one of {POLICIES}")
        self.continuation = continuation
        if fallback is not None:
            require_backend(body, "code-as-policy fallback", robot, execution_mode)
        from .allocation import make_strategy               # S8: task allocation strategy (default 'claim' = unchanged)
        self.alloc = make_strategy(self, allocation, **(allocation_options or {}))

    # ---------------- bookkeeping ----------------
    def note(self, event_type: str, **kw):
        if "kind" in kw:
            kw["task_kind"] = kw.pop("kind")
        rec = {"t": round(self.clock(), 3), "robot": self.me, "kind": event_type, **kw}
        with open(self.journal, "a") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")
        self.say(f"[{self.me}] {event_type} " + json.dumps({k: v for k, v in kw.items() if k in ('task', 'reason', 'skill', 'status')}, default=str))

    def refresh(self):
        self.canvas.g.reload()
        if self.canvas.store is not None:
            self.canvas.ledger = self.canvas.store.load_ledger(self.canvas.ns)

    def mem(self) -> MemoryGraph:
        """Provenance-filtered view of the shared canvas for decisions that allow actuation (positive preconditions,
        effects, success, navigation prerequisites). Facts stamped after now are not evidence yet."""
        return filtered_view(self.canvas.g, self.memory_filter, now=time.time() + 1.0)

    def memory_ids(self):
        return set(self.canvas.g.entities) | set(self.canvas.g.regions)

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

    def _feature_gate(self):
        """The robot's single ActuatorGate: feature-start readiness (takeover, fallback, restart reconciliation)
        refreshes the non-moving live probe through it (body_contract.feature_problem). Before own_actuators() there is
        no gate and require_backend refuses."""
        gate = getattr(self, "actuator", None)
        if gate is None:
            raise BackendNotReady("feature start blocked: no actuator gate owns this robot's adapter yet")
        return gate

    def _session_dispatch_guard(self, step):
        """Evaluated by the ActuatorGate INSIDE its command lock right before each dispatch. Steps of a task started by
        actuator takeover or restart reconciliation (active['session_feature']) and fallback dispatches
        (self._fallback_feature) must still hold a current session-bound report and the feature-start live probe
        (shared readiness.session_dispatch_problem); other work is not session-gated. Pure: no actuator call."""
        feature = getattr(self, "_fallback_feature", None) or (self.state.d.get("active") or {}).get("session_feature")
        if not feature:
            return None
        why = session_dispatch_problem(self.body.b, self.actuator, self.me, self.execution_mode)
        return f"{feature} per-command session check: {why}" if why else None

    # ---------------- startup ----------------
    def own_actuators(self):
        from ..agent.actuation import ActuatorGate, Fence, EffectVerifier, catalog_effects
        self.verifier = EffectVerifier(catalog_effects(self.catalog, self.me), self.body.observe_full)
        def fence():
            a = self.state.d.get("active")
            return Fence(self.log.log, a["task"], self.me, a["token"], lease_margin_s=3) if a else None
        self.actuator = ActuatorGate(self.me, self.body, str(self.state.path.parent), fence_provider=fence, verifier=self.verifier,
                                     stop_ack_timeout_s=1.0)   # stop must be acknowledged well inside the 3 s lease margin
        self.actuator.dispatch_guard = self._session_dispatch_guard   # per-command session check inside the gate lock
        self.agent.body = self.actuator
        if self.llm_agent:
            self.llm_agent.body = self.actuator

    def start(self):
        self.own_actuators()
        self.state.d["runs"] += 1; self.state.save()
        self.agent.observe({})
        contract = dict(getattr(self.body.b, "contract", {}) or {})
        self.log.publish("robot_online", self.me, payload={"skills": self.caps, "embodiment": self.resume.embodiment_class,
                                                            "backend": contract.get("backend", "unspecified"), "privileged": bool(contract.get("privileged")),
                                                            "execution_mode": self.execution_mode,
                                                            "restart": self.state.d["runs"] > 1},
                         event_id=f"online:{self.me}:{self.state.d['runs']}:{os.getpid()}")
        self.note("online", restart=self.state.d["runs"] > 1, caps=self.caps)
        try:
            self.recover()
        except BackendNotReady as e:                          # cannot reconcile safely: stay up, do nothing physical
            self.block(f"restart reconciliation blocked: {e}")

    def block(self, reason: str):
        """Fail closed: raise an operator alert and refuse new claims and duties until an operator resolves it."""
        if self.state.d.get("blocked"):
            return
        self.state.d["blocked"] = {"reason": reason, "t": self.clock()}; self.state.save()
        self.log.publish("operator_alert", self.me, payload={"reason": reason, "robot": self.me},
                         event_id=f"alert:{self.me}:{uuid.uuid4().hex[:8]}")
        self.note("blocked", reason=reason)

    def resolve_block(self, operator: str, note: str):
        """Operator-only: clear the block after the robot has been checked."""
        self.state.d.pop("blocked", None); self.state.save()
        self.note("unblocked", operator=operator, reason=note)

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
                require_backend(self.body.b, "restart reconciliation", self.me, self.execution_mode, gate=self._feature_gate())
                act["session_feature"] = "restart reconciliation"; self.state.save()   # every later step re-checked
                self.note("recover_continue", task=act["task"], step=act.get("step", 0), status=t.get("status"))
                if t.get("status") == "claimed":
                    act["phase"] = "reverify"; self.state.save()
        elif mine:
            require_backend(self.body.b, "restart reconciliation", self.me, self.execution_mode, gate=self._feature_gate())
            t = mine[0]
            self.note("recover_adopt", task=t["task_id"], status=t["status"], reason="store says the claim is mine; local checkpoint lost")
            if t["status"] != "claimed":
                self.body.observe_full(); self.refresh()
                self.log.fail(t["task_id"], self.me, t["claim_token"],
                              "local execution checkpoint missing after acceptance; body inspected, automatic replay refused")
                self.state.d["active"] = None
            else:
                self.state.d["active"] = {"task": t["task_id"], "token": t["claim_token"], "kind": t["payload"]["kind"], "env": t["payload"]["params"],
                                          "payload": t["payload"], "step": None, "phase": "reverify",
                                          "session_feature": "restart reconciliation"}
            self.state.save()

    # ---------------- main loop ----------------
    def wake(self):
        """Wake the loop early (e.g. from a handover notifier). Wake-up only: the log is still the source of truth."""
        self._wake.set()

    def wait(self, timeout_s: float):
        self._wake.wait(timeout_s); self._wake.clear()

    def tick(self) -> str:
        if self.state.d.get("blocked"):
            return "blocked"
        self.refresh()
        self.read_events()
        if self.state.d.get("active"):
            self.work(); return "task"
        t = self.pick()
        if t is not None:
            return "task" if self.take(t) else "idle"
        if getattr(self.alloc, "engaged", None) is not None and self.alloc.engaged(self.clock()):
            return "idle"                                  # deliberating on a task: stay available, no duty
        return "duty" if self.duty() else "idle"

    def read_events(self):
        evs = self.log.poll(self.me, self.caps, after_seq=self.state.d["cursor"], limit=200)
        for e in evs:
            self.state.d["cursor"] = max(self.state.d["cursor"], int(e.get("seq") or 0))
            eid = e.get("event_id") or e.get("id")
            if self.state.seen(eid):
                continue                                             # at-least-once delivery: dedupe by event id
            self.state.mark(eid)
            self.alloc.on_event(e)
            if e.get("producer") != self.me and e.get("created_by") == self.me and e.get("kind") in ("reject", "fail", "expire", "release", "lease_expired"):
                self.note("my_offer_" + e["kind"], task=e.get("task_id"), reason=e.get("reason"), by=e.get("producer"))
            if e.get("kind") == "complete" and e.get("task_id") in self.state.d["waiting"]:
                self.note("evidence_arrived", task=self.state.d["waiting"].pop(e["task_id"]))
        self.state.save()

    def pick(self) -> Optional[Dict[str, Any]]:
        now = time.time()
        cands = []
        for t in self.log.tasks(statuses=["offered"]):
            tid, p = t["task_id"], t.get("payload") or {}
            if t.get("recipient") not in (None, "", self.me) or self.me in (t.get("rejected_by") or []):
                continue
            if H.validate_payload(self.pack, p, known=self.memory_ids() | set(p.get("refs") or [])):   # refs vouched by the store
                continue
            k = self.pack.handovers[p["kind"]]
            gaps = self.gaps_for(k, p["params"])
            if gaps:
                self.alloc.on_ineligible(t, k, gaps)
                continue
            first = self.state.d["first_seen"].setdefault(tid, now)
            if tid in self.state.d["waiting"].values() and now - self.state.d["first_seen"].get("w:" + tid, 0) < 30:
                continue
            cands.append({"t": t, "k": k, "preferred": self.preferred(k), "first": first})
        self.state.save()
        if not cands:
            return None
        return self.alloc.select(cands, now)            # claim (default): role-hint deferral, then oldest offer first

    def take(self, t) -> bool:
        p = t["payload"]; k = self.pack.handovers[p["kind"]]
        time.sleep(random.uniform(0, self.jitter))
        token = self.log.claim(t["task_id"], self.me, self.caps, k.lease_s)
        self.alloc.on_claim_result(t, token)
        if not token:
            return False
        prev = t.get("claimed_by")
        if prev in (None, self.me):                          # after a lease expiry the store reopened it: who held it?
            exp = [e for e in self.log.history(t["task_id"]) if e.get("kind") == "lease_expired"]
            prev = exp[-1].get("expired_claim_of") if exp else None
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
        if a.get("takeover_from"):
            try:
                require_backend(self.body.b, "actuator takeover", self.me, self.execution_mode, gate=self._feature_gate())
            except BackendNotReady as e:
                self.log.reject(a["task"], self.me, str(e), token=a["token"])
                self.note("takeover_blocked", task=a["task"], reason=str(e))
                self.state.d["active"] = None; self.state.save(); return
            a["session_feature"] = "actuator takeover"; self.state.save()       # every later step re-checked in the gate
            from ..agent.actuation import prior_actuation, takeover_check, IDEMPOTENT
            history = self.log.history(a["task"])
            prior = [x for x in prior_actuation(history) if x.get("action") not in IDEMPOTENT]
            verdict = takeover_check(history, self.verifier)
            self.note("takeover_checked", task=a["task"], result=verdict)
            if self.continuation != "restart":
                if not self.continue_takeover(a, k, history):  # S7 ledger/state continuation (default off)
                    return
            elif prior:
                self.body.observe_full(); self.refresh()
                why = "prior claimant may have actuated; partial-task takeover needs fresh backend/operator reconciliation"
                self.log.reject(a["task"], self.me, why, token=a["token"], event_id=f"{a['task']}:takeover-refused:{self.me}:{a['token']}")
                # Agentic e2e A4 (2026-11-12): the refusal left the task offered with no robot able to take it safely
                # (every later claimant sees the same prior actuation), stranded without notice. Escalate explicitly: one
                # operator alert per task (deterministic event id, so later refusals do not repeat it), linked to the task
                # so its producer sees it, naming the unverified prior actions and the claimant that performed them.
                self.log.publish("operator_alert", self.me,
                                 payload={"reason": why, "robot": self.me, "task": a["task"], "kind": "takeover_refused",
                                          "takeover_from": a.get("takeover_from"), "verdict": verdict,
                                          "prior_actions": [{"action": x.get("action"), "target": x.get("target")} for x in prior][:10]},
                                 refs=[], task_id=a["task"], event_id=f"{a['task']}:takeover-refused-alert")
                self.note("takeover_escalated", task=a["task"], reason=why)
                self.state.d["active"] = None; self.state.save(); return
        res = H.check_atoms(self.mem(), k.preconditions, a["env"], time.time(), k.freshness_s, block_g=self.canvas.g)
        if res.ok:
            start, why = a.get("step") or 0, None
            if self.continuation == "state" and not a.get("takeover_from"):
                from .continuation import state_resume_point
                start, why = state_resume_point(self.canvas.g, self.catalog, k, res.env, self.me, time.time())
            elif a.get("start_step") is not None:
                start, why = int(a["start_step"]), (a.get("continuation_reason") or "")
            extra = {} if self.continuation == "restart" else {"continuation": self.continuation, "start_step": start, "continuation_reason": why}
            self.log.ack(a["task"], self.me, a["token"], payload={"preconditions_checked": res.checked, "env": res.env, "checked_at": time.time(),
                                                                 "takeover_from": a.get("takeover_from"), **extra},
                         lease_s=k.lease_s, event_id=f"{a['task']}:ack:{self.me}:{a['token']}")
            a.update(env=res.env, phase="accepted", step=start)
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
                    self.offer(tid, e.kind, params, evidence=[], cause=a["task"], vouched=(a.get("payload") or {}).get("refs") or [])
                    self.state.d["waiting"][tid] = a["task"]; self.state.d["first_seen"]["w:" + a["task"]] = time.time()
            self.log.release(a["task"], self.me, a["token"], ("stale: " if res.stale else "not yet: ") + why, event_id=f"{a['task']}:release:{self.me}:{n}")
            self.note("released", task=a["task"], reason=why)
        self.state.d["active"] = None; self.state.save()

    def continue_takeover(self, a, k, history) -> bool:
        """S7 continuation of a task another robot claimed before (continuation != "restart"; see continuation.py).
        Observes the body first (fresh memory), then either sets a["start_step"] and returns True, or fails the task
        explicitly (terminal, producer notified) and returns False. Never replays an ambiguous side-effecting step."""
        from .continuation import ledger_decision, state_resume_point, held_by_other, recipe_objects
        t_claim = self.body.sensor_now()                   # evidence must be measured after this reading
        self.body.observe_full(); self.refresh()
        now = time.time()
        if self.continuation == "ledger":
            def fresh(skill, params):
                if t_claim is None:
                    return False, [], ["ambiguous: adapter has no sensor clock to bound the takeover observation"]
                return self.fresh_effects(skill, params, measured_after=t_claim)
            dec = ledger_decision(history, k, a["env"], self.catalog, self.me, a.get("token"), self.canvas.g, fresh, now)
        else:
            held = held_by_other(self.canvas.g, recipe_objects(k, a["env"]), self.me)
            if held:
                dec = {"decision": "fail", "start": 0, "reason": "cannot continue: " + ", ".join(f"{o} is held by {h}" for o, h in held)}
            else:
                s, why = state_resume_point(self.canvas.g, self.catalog, k, a["env"], self.me, now)
                dec = {"decision": "continue", "start": s, "reason": why}
        self.note("continuation", task=a["task"], reason=dec["reason"], status=dec["decision"], start=dec["start"], policy=self.continuation)
        if dec["decision"] != "continue":
            # The store allows fail only after accept, and this robot verified nothing it could accept: it refuses the
            # claim (task stays offered to other capable robots) AND raises an explicit operator alert on the task, so a
            # task nobody else can take is escalated, not silently stranded.
            why = f"takeover continuation ({self.continuation}): {dec['reason']}"[:500]
            self.log.reject(a["task"], self.me, why, token=a["token"], event_id=f"{a['task']}:continuation-refused:{self.me}:{a['token']}")
            self.log.publish("operator_alert", self.me, payload={"reason": why, "robot": self.me, "task": a["task"], "kind": "continuation"},
                             refs=[], task_id=a["task"], event_id=f"{a['task']}:continuation-alert:{self.me}:{a['token']}")
            self.state.d["active"] = None; self.state.save()
            return False
        a["start_step"], a["continuation_reason"] = dec["start"], dec["reason"]; self.state.save()
        return True

    def prereqs(self, skill: str, params: Dict[str, Any]) -> List[Dict[str, Any]]:
        if not self.resume.mobile:
            return []
        spec = self.catalog.get(skill)
        tgt = next((params.get(c.b) for c in spec.pre if c.pred in SPATIAL and c.a == "self" and c.b in params), None)
        if tgt is None or skill in ("navigate_to", "carry"):
            return []
        near = self.mem().current(self.me, "near")      # skipping navigation needs trusted evidence of being there
        return [] if (near is not None and near.obj == tgt) else [{"action": "navigate_to", "target": tgt, "args": {}}]

    def agent_thread(self, a, kind: str) -> str:
        """LangGraph thread of the current attempt: robot | task | claim token | step | agent kind."""
        ctx = getattr(self.body, "context", None) or (a.get("task"), a.get("step"))
        return f"{self.me}|{a['task']}|{a.get('token')}|{ctx[1]}|{kind}"

    def act(self, a, skill: str, params: Dict[str, Any]) -> Dict[str, Any]:
        fp = self.catalog.get(skill).first_param()
        in_args = fp is None or isinstance(params.get(fp), list)
        main = {"action": skill, "target": None if in_args else params.get(fp), "args": {k: v for k, v in params.items() if in_args or k != fp}}
        seq = self.prereqs(skill, params) + [main]
        label = f"{a['kind']}/{skill}"
        if self.llm_agent is not None:
            goal = (f"Handover task {a['task']} ({a['kind']}). Do exactly: action \"{skill}\" with target {json.dumps(main['target'])} and args "
                    f"{json.dumps(main['args'])}." + (" First: " + ", ".join(f"{x['action']}({x['target']})" for x in seq[:-1]) + "." if len(seq) > 1 else "")
                    + " When it has succeeded (see history), return an empty plan.")
            try:
                out = self.llm_agent.run(goal, task_id=a["task"], max_steps=len(seq) + 2, thread_id=self.agent_thread(a, "llm"))
                self.refresh()
                esc = out.get("outcome") == "escalated"       # RetryGuard terminal outcome (e2e E1: was never seen)
                if H.effects_hold(self.mem(), self.catalog, skill, params, self.me, block_g=self.canvas.g)[0]:
                    return {"agent": "llm", "history": out.get("history", []), "escalated": esc}
                self.note("llm_unverified", task=a["task"], skill=skill, reason="effects not verified; no automatic pinned replay")
                return {"agent": "llm", "history": out.get("history", []), "escalated": esc}
            except Exception as e:
                why = f"{type(e).__name__}: {str(e)[:200]}"
                self.note("llm_error", task=a["task"], skill=skill, reason=why)
                return {"agent": "llm", "history": [{"success": False, "failure_reason": why}]}
        self.pinned.q = [{"step": i + 1, **x} for i, x in enumerate(seq)]
        out = self.agent.run(f"{label}: " + "; ".join(f"{x['action']}({x['target']})" for x in seq), task_id=a["task"], max_steps=len(seq) + 1,
                             thread_id=self.agent_thread(a, "pinned"))
        return {"agent": "pinned", "history": out.get("history", []), "escalated": out.get("outcome") == "escalated"}

    def gate_for(self, a, k):
        def gate(step):
            try:
                ident = step.get("_cmd") if isinstance(step.get("_cmd"), dict) else {}
                # the ActuatorGate's journal id (passed in step["_cmd"] since #59), so the note matches the journal
                cmd = ident.get("cmd_id") or step.get("cmd_id") or f"{self.me}-{uuid.uuid4().hex[:12]}"
                self.log.progress(a["task"], self.me, a["token"], payload={"about_to": step.get("action"), "target": step.get("target"), "cmd_id": cmd},
                                  lease_s=k.lease_s, note=f"actuation:{cmd} {step.get('action')} {step.get('target')}")
            except self.log.Refused as e:
                self.lease_lost = str(e)
                raise LeaseLost(f"lease/claim lost before {step.get('action')}: {e}")
        return gate

    def pending_actions(self, task: str, i: int) -> List[Dict[str, Any]]:
        return [x for x in self.state.d["actions"].values() if x["task"] == task and x["step"] == i and x["status"] in ("dispatched", "succeeded")]

    def fresh_effects(self, skill: str, params: Dict[str, Any], measured_after: Optional[float] = None):
        """Effects checked ONLY against a new full body observation (never accumulated memory): an old matching fact
        cannot pass after a failed or occluded observation. Returns (ok, evidence, missing).

        measured_after (adapter sensor clock, read when the action ended):
          * every fact used as evidence must carry a measurement stamp STRICTLY after it: the fact's own stamp, else the
            observation's stamp. Older, equal or unstamped facts are dropped (a cached/pre-action reading proves nothing).
          * a negated effect holds only if its subject was MEASURED by this observation: it appears in a usable fact, or
            as an entity with its own stamp (strictly after measured_after) or measured=True. Merely listing an entity
            id (e.g. a static scene catalogue) is not observing its absence."""
        obs = self.body.observe_full(); self.refresh()
        obs_stamp = obs.get("stamp")

        def stamp_of(x):
            s = x.get("stamp", obs_stamp)
            try:
                return None if s is None else float(s)
            except (TypeError, ValueError):
                return None

        def fresh_enough(st):
            return measured_after is None or (st is not None and st > float(measured_after))

        facts, stale, untrusted = [], [], []
        privileged = bool((getattr(self.body.b, "contract", {}) or {}).get("privileged"))
        for f in obs.get("facts", []):
            # the BACKEND's provenance, never relabelled (same rule as GuardedBody.ingest): privileged adapters are
            # privileged_sim, otherwise the fact's / observation's own source, else unknown
            src = "privileged_sim" if privileged else (f.get("source") or obs.get("source") or "unknown")
            f = {**f, "_source": src}
            if not self.memory_filter.accepts_evidence(SimpleNamespace(source=src, observer=f.get("observer") or self.me,
                                                                       valid_from=-math.inf, valid_to=None)):
                untrusted.append(f); continue
            (facts if fresh_enough(stamp_of(f)) else stale).append(f)
        missing: List[str] = []
        if untrusted:
            missing.append(f"ignored {len(untrusted)} observed fact(s) whose provenance this execution mode does not admit "
                           f"({sorted({x['_source'] for x in untrusted})})")
        if measured_after is not None and stale:
            missing.append(f"ambiguous: {len(stale)} observed fact(s) with stamp not after the action end {measured_after} "
                           f"(adapter sensor clock; observation stamp {obs_stamp}) ignored")
        fresh = MemoryGraph()
        for e in obs.get("entities", []):
            fresh.add_entity(**{k: e[k] for k in ("id", "type", "label", "aliases", "attrs") if k in e})
        for f in facts:
            fresh.assert_fact(f["subject"], f["predicate"], f["obj"], self.clock(), observer=self.me, source=f["_source"])
        blocking = MemoryGraph()                         # negated effects: any observed fact (trusted or not) still blocks
        for e in obs.get("entities", []):
            blocking.add_entity(**{k: e[k] for k in ("id", "type", "label", "aliases", "attrs") if k in e})
        for f in facts + untrusted:
            blocking.assert_fact(f["subject"], f["predicate"], f["obj"], self.clock(), observer=self.me, source=f["_source"])
        ok, ev, held_missing = H.effects_hold(fresh, self.catalog, skill, params, self.me, block_g=blocking)
        missing += held_missing
        measured = set()
        for f in facts:
            measured.add(str(f.get("subject")))
            o = f.get("obj")
            if isinstance(o, str):
                measured.add(o)
        for e in obs.get("entities", []):
            st = e.get("stamp")
            own = None
            try:
                own = None if st is None else float(st)
            except (TypeError, ValueError):
                own = None
            if (own is not None and fresh_enough(own)) or (e.get("measured") is True and fresh_enough(stamp_of({}))):
                measured.add(str(e.get("id")))
        for c in self.catalog.get(skill).effects:          # a negation holds in an empty graph: require measured absence
            if c.negated and not c.derived:
                _, subj, _ = c.bind(params, self.me)
                unseen = [v for v in (subj if isinstance(subj, list) else [subj]) if str(v) not in measured]
                if unseen:
                    ok = False; missing.append(f"unverified: not {c.pred} for {unseen}, which the fresh observation did not see (measure)")
        if ok and not ev:
            ok, missing = False, missing + ["fresh observation has no positive evidence of the effect"]
        return ok, ev, missing

    def claim_lost_reason(self, a) -> Optional[str]:
        if self.lease_lost:
            return self.lease_lost
        from ..agent.actuation import Fence
        return Fence(self.log.log, a["task"], self.me, a["token"], lease_margin_s=0).check()

    def stop_after_claim_loss(self, a, i: int, skill: str, why: str):
        """Claim lost, or the post-fallback check itself failed: stop and wait (bounded) for the ack, record the step as
        ambiguous locally, and make NO further task transition. An unacknowledged stop (False, a non-canonical answer,
        a timeout or an exception: crossbot.agent.actuation.call_stop) blocks this robot with an operator alert."""
        st = self.body.stop_status(f"claim lost after {skill}: {why}")
        acked = st["acked"]
        self.state.d.setdefault("ambiguous", {})[f"{a['task']}:{i}"] = {"skill": skill, "reason": why, "stop_acked": acked,
                                                                         "stop_quiescent": st["quiescent"], "stop_detail": st["detail"],
                                                                         "stop_method": st["method"], "t": self.clock()}
        self.note("safe_stop", task=a["task"], i=i, reason=why, stop_acked=acked, stop_detail=st["detail"], after="fallback")
        self.state.d["active"] = None; self.state.save()
        if not acked:
            self.block(f"stop not acknowledged after {skill} on {a['task']}: {why} ({st['detail']})")

    def stops_snapshot(self):
        g = getattr(self, "actuator", None)
        return (getattr(g, "last_stop", None), self.body.last_stop)

    def unacked_stop(self, before) -> Optional[str]:
        """A stop issued since `before` (a stops_snapshot()) by the ActuatorGate watchdog or the GuardedBody that was NOT
        acknowledged, else None."""
        for src, prev, cur in zip(("gate", "body"), before, self.stops_snapshot()):
            if cur is not None and cur is not prev and not cur.get("acked"):
                return f"{src} stop not acknowledged: {cur.get('detail')}"
        return None

    def reconcile(self, a, i: int, skill: str, params: Dict[str, Any]) -> str:
        """An earlier process sent a command for this step and died before recording the outcome. Never repeat it
        blindly: observe the body now, then decide. Returns done | ambiguous: <why>.

        'done' needs POSITIVE evidence MEASURED after the dispatch: the boundary is the adapter sensor-clock reading
        stored when each of this step's commands was dispatched (latest one), and every evidence fact needs its own
        (or the observation's) stamp strictly after it (fresh_effects(measured_after=...)). No dispatch record, a
        dispatch without a sensor-clock reading or a gate cmd_id, an adapter without a sensor clock now, or a clock that
        reads earlier than the dispatch all leave the outcome ambiguous. The evidence of a 'done' is kept in
        self.last_reconcile_evidence (written to the gate journal via mark_reconciled)."""
        self.last_reconcile_evidence = []
        pend = self.pending_actions(a["task"], i)
        if not pend:
            return "ambiguous: no dispatch record for this step; cannot bound the evidence in time"
        if any(p.get("cmd_id") is None for p in pend):
            return "ambiguous: a dispatch of this step has no gate cmd_id; cannot correlate it with the actuator journal"
        stamps = [p.get("sensor_t") for p in pend]
        if any(t is None for t in stamps):
            return "ambiguous: a dispatch of this step has no adapter sensor-clock reading; evidence cannot be shown to follow it"
        boundary = max(float(t) for t in stamps)
        now = self.body.sensor_now()
        if now is None:
            return "ambiguous: adapter has no sensor clock now; cannot establish that evidence follows the dispatch"
        if now < boundary:
            return f"ambiguous: adapter sensor clock {now} reads earlier than the dispatch {boundary} (clock reset or regression)"
        ok, ev, missing = self.fresh_effects(skill, params, measured_after=boundary)
        if ok and ev:                                     # positive, freshly sensed outcome after the dispatch
            self.last_reconcile_evidence = list(ev)
            return "done"
        return ("ambiguous: fresh body observation does not prove the interrupted action's outcome after its dispatch "
                f"(sensor t {boundary}): " + "; ".join(missing)[:300] + "; operator/backend reconciliation required")

    def fallback_trigger(self, result: Dict[str, Any], verified: bool, elapsed_s: float) -> Optional[str]:
        h = result.get("history") or []
        if result.get("escalated") or any(x.get("escalated") or "escalated" in str(x.get("failure_reason", "")) for x in h):
            return "escalation"
        if elapsed_s > self.step_timeout_s:
            return "timeout"
        if any((x.get("confidence") is not None and float(x["confidence"]) < self.min_confidence) for x in h):
            return "low_confidence"
        if not h or all(x.get("suppressed") for x in h):
            return "no_progress"
        if not verified:
            return "verification_failed"
        return None

    def run_fallback(self, a, skill: str, params: Dict[str, Any], trigger: str, reason: str) -> Dict[str, Any]:
        try:
            require_backend(self.body.b, "code-as-policy fallback", self.me, self.execution_mode, gate=self._feature_gate())
        except BackendNotReady as e:
            self.note("fallback_blocked", task=a["task"], reason=str(e))
            return {"status": "declined", "reason": str(e), "commands": []}
        backend = self.body.b
        contract = dict(getattr(backend, "contract", {}) or {})
        ctx = SimpleNamespace(**{
            "robot": self.me, "resume": self.resume, "manifest": self.manifest, "task_id": a["task"], "token": a["token"],
            "canvas": self.canvas, "body": self.actuator, "observe_full": self.body.observe_full, "catalog": self.catalog,
            "registry": self.registry, "clock": self.clock, "note": self.note, "execution_mode": self.execution_mode,
            # Optional sensor-backed fields come ONLY from the concrete adapter; absent -> None, never fabricated.
            # ctx.clock is the runtime clock; it is not assumed to equal the camera/simulation clock (use ctx.now).
            "now": getattr(backend, "now", None), "perceive": getattr(backend, "perceive", None),
            "map_frame": getattr(backend, "map_frame", None), "concepts": getattr(backend, "concepts", None),
            # sensor-clock identity for capture stamps, measured face normals and measured skill effects: forwarded
            # only when the concrete adapter provides them (a non-empty clock name; callables), never synthesized.
            "sensor_clock": _clock_name(getattr(backend, "sensor_clock", None)),
            "surface_normal": _callable_or_none(getattr(backend, "surface_normal", None)),
            "check_effect": _callable_or_none(getattr(backend, "check_effect", None)),
            "backend_mode": contract.get("mode"),
            "fallback_execution": contract.get("fallback_execution") is True})
        self.note("fallback_started", task=a["task"], skill=skill, trigger=trigger, reason=reason[:300])
        self._fallback_feature = "code-as-policy fallback"     # its dispatches are re-checked inside the gate lock
        try:
            out = self.fallback.run(ctx, skill, params, {"trigger": trigger, "reason": reason})
        except Exception as e:
            out = {"status": "ambiguous", "reason": f"{type(e).__name__}: {e}", "evidence": [], "commands": []}
        finally:
            self._fallback_feature = None
        if out.get("status") not in ("succeeded", "failed", "ambiguous", "declined"):
            out = {"status": "ambiguous", "reason": f"invalid fallback status {out.get('status')!r}", "evidence": [], "commands": []}
        self.note("fallback_finished", task=a["task"], skill=skill, trigger=trigger, result=out)
        return out

    def execute(self, a, k):
        import threading
        self.lease_lost = None
        self.body.gate = self.gate_for(a, k)
        stop = threading.Event()
        def renew():
            while not stop.wait(max(0.1, k.lease_s / 3)):
                try:
                    self.log.progress(a["task"], self.me, a["token"], lease_s=k.lease_s, payload={"heartbeat": True})
                except self.log.Refused as e:
                    self.lease_lost = str(e); return
        heartbeat = threading.Thread(target=renew, daemon=True); heartbeat.start()
        try:
            return self._execute(a, k)
        finally:
            stop.set(); heartbeat.join(timeout=2)
            self.body.gate = lambda step: None; self.body.context = None

    def _execute(self, a, k):
        if a["phase"] == "accepted":
            self.log.progress(a["task"], self.me, a["token"], payload={"phase": "started"}, lease_s=k.lease_s, event_id=f"{a['task']}:start:{self.me}:{a['token']}")
            a["phase"] = "running"; self.state.save()
        if self.planning == "goal":                 # the robot's reasoning model plans the steps; no recipe is read
            if not self._execute_goal(a, k):
                return
        for i in (range(a.get("step") or 0, len(k.recipe)) if self.planning != "goal" else []):
            st = k.recipe[i]
            skill, params = self.catalog.canonical(st.skill), H.subst(st.params, a["env"])
            ok, why = False, ""
            pend = self.pending_actions(a["task"], i)
            if pend:
                verdict = self.reconcile(a, i, skill, params)
                for x in pend:
                    x["status"] = "reconciled:" + verdict.split(":")[0]
                self.state.save(); self.note("reconciled", task=a["task"], i=i, skill=skill, reason=verdict)
                if verdict.startswith("ambiguous"):
                    self.log.fail(a["task"], self.me, a["token"], f"ambiguous outcome of interrupted step {i} {skill}: {verdict}",
                                  event_id=f"{a['task']}:fail:{self.me}")
                    self.state.d["active"] = None; self.state.save(); return
                if verdict == "done":
                    # record the runtime's own fresh-observation verdict; re-verifying each command with the gate's
                    # per-command verifier could leave it 'unknown' and block every later side-effecting command
                    detail = (f"step {i} {skill} verified done from a fresh body observation at restart; evidence facts "
                              + ", ".join(map(str, self.last_reconcile_evidence)))
                    step_cmds = {x["cmd_id"] for x in pend}           # reconcile() refused any dispatch without a cmd_id
                    for cmd in self.actuator.journal.unresolved():
                        if cmd.get("task_id") == a["task"] and cmd["cmd_id"] in step_cmds:
                            self.actuator.mark_reconciled(cmd["cmd_id"], "done", detail)
                    a["step"] = i + 1; self.state.save(); continue
            self.body.context = (a["task"], i)
            for attempt in range(1):                 # no blind replay of potentially-effectful actions
                t_step = time.monotonic()
                stops_before = self.stops_snapshot()
                r = self.act(a, skill, params)
                unacked = self.unacked_stop(stops_before)
                if self.lease_lost or unacked:
                    self.note("safe_stop", task=a["task"], i=i, reason=self.lease_lost or unacked, stop_acked=not unacked)
                    self.state.d["active"] = None; self.state.save()
                    if unacked:                      # moving or unknown body: no new claims or duties until an operator checks it
                        self.block(f"{unacked} during {skill} on {a['task']}")
                    return
                self.refresh()
                ok, ev, missing = H.effects_hold(self.mem(), self.catalog, skill, params, self.me, block_g=self.canvas.g)
                fails = [h.get("failure_reason") for h in r["history"] if not h.get("success")]
                why = "; ".join(missing + [f for f in fails if f])
                trigger = self.fallback_trigger(r, ok, time.monotonic() - t_step)
                ambiguous = any(x.get("ambiguous") or x.get("stale") for x in r.get("history", [])) or any(
                    x.get("task_id") == a["task"] for x in self.actuator.journal.unresolved())
                if ambiguous:
                    ok, why, trigger = False, "primary outcome ambiguous or stale; fallback and automatic replay refused", None
                if ok:
                    trigger = None              # observed success must not be repeated for low confidence/elapsed time
                if trigger and self.fallback is not None and not self.lease_lost:
                    fb = self.run_fallback(a, skill, params, trigger, why)
                    unacked_fb = self.unacked_stop(stops_before)      # a gate watchdog stop during the fallback
                    lost = self.claim_lost_reason(a)
                    if lost or unacked_fb:                            # renewal failed / unacked stop: no transitions
                        self.stop_after_claim_loss(a, i, skill, "; ".join(x for x in (lost, unacked_fb) if x))
                        if unacked_fb:                                # a later acked stop must not mask the earlier one
                            self.block(f"{unacked_fb} during fallback {skill} on {a['task']}")
                        return
                    now_fn = getattr(self.body.b, "now", None)        # adapter sensor clock (symbolic world clock in tests)
                    try:
                        t_end = float(now_fn()) if callable(now_fn) else None
                        if t_end is None:
                            ok, ev, missing = False, [], ["ambiguous: adapter has no sensor clock to prove a post-fallback measurement"]
                        else:
                            ok, ev, missing = self.fresh_effects(skill, params, measured_after=t_end)
                    except Exception as e:                           # cannot check what happened: stop, no transition
                        self.stop_after_claim_loss(a, i, skill, f"post-fallback observation failed: {type(e).__name__}: {e}"); return
                    if fb.get("status") == "ambiguous":
                        ok, why = False, "fallback ambiguous: " + str(fb.get("reason"))
                    elif not ok:
                        why = f"fallback {fb.get('status')}: {fb.get('reason')}; " + "; ".join(missing)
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
        res = H.check_atoms(self.mem(), k.success, a["env"], time.time(), k.freshness_s, block_g=self.canvas.g)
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

    # ---------------- goal-level planning (planning == "goal") ----------------
    def _execute_goal(self, a, k) -> bool:
        """Closed-loop goal planning: ask the reasoning model (task_planner) for the remaining steps from the current
        memory, execute ONE step through the same act()/gate path as recipe steps, observe, record, ask again. Ends when
        the model says the goal holds (the success atoms are verified after this returns) or on the step/failure limits.
        Returns False when the task was failed here."""
        from . import task_planner as TPL
        hist = a.setdefault("goal_history", [])
        caps = [s for s in self.caps if s in self.manifest.primitives] if hasattr(self.manifest, "primitives") else list(self.caps)
        skills = TPL.skills_text(self.catalog, caps)
        rules = TPL.rules_text(self.pack)
        feedback, calls, fails_in_row = "", 0, 0
        max_exec, max_calls = 14, 16

        def fail(why):
            self.log.fail(a["task"], self.me, a["token"], why[:500], event_id=f"{a['task']}:fail:{self.me}")
            self.note("failed", task=a["task"], reason=why); self.state.d["active"] = None; self.state.save()
            return False
        while True:
            if sum(1 for h in hist if h.get("executed")) >= max_exec or calls >= max_calls:
                return fail(f"goal planning: limit reached ({len(hist)} steps, {calls} planner calls) without the goal")
            self.refresh(); g = self.mem()
            res = H.check_atoms(g, k.success, a["env"], time.time(), k.freshness_s, block_g=self.canvas.g)
            known = self.memory_ids()
            ents = sorted(e for e in known if not str(e).startswith(("chair_", "seat")))[:60]
            emb = TPL.reach_table(self.me, self.resume, self.pack, self.canvas.g, ents)
            prompt = TPL.build_prompt(self.me, a["kind"], k, a["env"], skills, rules, emb, TPL.facts_text(g), hist,
                                      feedback + (" Memory check: the goal is NOT yet verified (missing: " + "; ".join(res.missing + res.stale) + ")."
                                                  if not res.ok and hist else ""))
            calls += 1
            try:
                txt, dt = self.planner.ask(prompt)
            except Exception as e:
                return fail(f"goal planning: planner unreachable: {type(e).__name__}: {str(e)[:200]}")
            try:                                          # evidence: every prompt and reply the planner saw
                pdir = self.journal.parent / "planner_calls"; pdir.mkdir(parents=True, exist_ok=True)
                (pdir / f"{a['task']}_{calls:02d}.txt").write_text(prompt + "\n\n===== REPLY =====\n" + txt, encoding="utf-8")
            except Exception:
                pass
            out = TPL.parse_plan(txt)
            if out is None:
                feedback = "Your last answer had no parsable JSON with a 'plan' key. Answer with ONLY the JSON."
                self.note("plan_unparsable", task=a["task"], reason=txt[-400:]); continue
            plan = [p for p in out.get("plan") or [] if isinstance(p, dict)]
            self.note("plan", task=a["task"], call=calls, planner=f"{self.planner.model}", latency_s=round(dt, 1),
                      reasoning=str(out.get("reasoning"))[:800], plan=plan, goal_holds=out.get("goal_holds"), verified=res.ok)
            a.setdefault("plans", []).append({"call": calls, "t": time.time(), "reasoning": out.get("reasoning"), "plan": plan,
                                              "goal_holds": out.get("goal_holds"), "memory_success": res.ok}); self.state.save()
            if not plan:
                if res.ok:
                    return True
                feedback = "You returned an empty plan but the goal is not verified in memory."
                if calls >= 3 and not any(h.get("executed") for h in hist[-3:]):
                    return fail("goal planning: planner stopped but the goal does not hold: " + "; ".join(res.missing + res.stale))
                continue
            step = plan[0]
            bad = TPL.validate_step(step, self.catalog, caps, known)
            if bad:
                hist.append({"skill": step.get("skill"), "params": step.get("params"), "ok": False, "why": "REJECTED before execution: " + bad, "executed": False})
                self.note("plan_step_rejected", task=a["task"], reason=bad); self.state.save()
                feedback = ""; continue
            skill, params = self.catalog.canonical(step["skill"]), dict(step["params"])
            n = len(hist)
            self.body.context = (a["task"], n)
            stops_before = self.stops_snapshot()
            r = self.act(a, skill, params)
            unacked = self.unacked_stop(stops_before)
            if self.lease_lost or unacked:
                self.note("safe_stop", task=a["task"], i=n, reason=self.lease_lost or unacked, stop_acked=not unacked)
                self.state.d["active"] = None; self.state.save()
                if unacked:
                    self.block(f"{unacked} during {skill} on {a['task']}")
                return False
            self.refresh()
            ok, ev, missing = H.effects_hold(self.mem(), self.catalog, skill, params, self.me, block_g=self.canvas.g)
            fails = [h.get("failure_reason") for h in r["history"] if not h.get("success")]
            why = "; ".join(missing + [f for f in fails if f])
            hist.append({"skill": skill, "params": params, "arm": step.get("arm"), "ok": bool(ok), "why": why[:300] or None,
                         "executed": True, "planned_by": self.planner.model, "plan_call": calls})
            self.state.save()
            self.note("step", task=a["task"], i=n, skill=skill, params=params, ok=ok, agent="goal_planner", reason=why[:300], evidence=ev)
            self.log.progress(a["task"], self.me, a["token"], payload={"step": n + 1, "skill": skill, "params": params, "ok": bool(ok),
                              "planned_by": self.planner.model}, lease_s=k.lease_s, event_id=f"{a['task']}:gstep{n + 1}:{self.me}:{a['token']}")
            fails_in_row = 0 if ok else fails_in_row + 1
            if fails_in_row >= 3:
                return fail(f"goal planning: 3 failed steps in a row, last {skill}{params}: {why}"[:500])
            feedback = ""

    def offer(self, tid: str, kind: str, params: Dict[str, Any], evidence: List[str], cause: Optional[str], vouched=()):
        payload = H.make_payload(self.pack, kind, params, known=self.memory_ids() | set(vouched))
        self.log.offer(tid, kind, self.me, recipient=self.alloc.recipient_for(kind, payload), required_capabilities=payload["required_skills"], refs=payload["refs"],
                       evidence=evidence, causes=[cause] if cause else [], payload=payload, event_id=f"{tid}:offer")
        self.note("offered", task=tid, kind=kind, cause=cause)

    def emit_followons(self, a):
        k = self.pack.handovers[a["kind"]]
        for e in k.emits:
            res = H.check_atoms(self.mem(), e.when, a["env"], time.time(), block_g=self.canvas.g)
            if not res.ok:
                self.note("emit_skipped", task=a["task"], kind=e.kind, reason=res.missing); continue
            params = H.subst(e.params, res.env)
            ev = sorted({fid for c in res.checked for fid in c["fact_ids"][:1]})
            if e.offer:
                self.offer(H.task_id_for(self.me, e.kind, params, a["task"]), e.kind, params, ev, a["task"],
                           vouched=(a.get("payload") or {}).get("refs") or [])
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
                             event_id=f"duty:{self.me}:{i}:{time.time_ns()}")
            self.note("duty", skill=d.skill, ok=okk)
            return True
        return False


# ---------------- process entry ----------------
def planning_retriever(name: str = "graphrag"):
    """Retriever class for the planner's memory context (RobotAgent.retrieve applies the runtime's MemoryFilter view
    first). 'graphrag' (default since e2e 2026-11-12): query-relevant facts; 'recent' (RecentRetriever, protocol tests only):
    the k newest facts regardless of the goal, measured at recall@15 0.09 for an entity's current location among
    ~300 facts (docs/evidence/agentic_e2e_20261112, area C)."""
    if name == "recent":
        from .retrieval import RecentRetriever
        return RecentRetriever
    if name == "graphrag":
        from ..retrieval.graphrag import GraphRAGRetriever
        return GraphRAGRetriever
    raise ValueError(f"unknown planning retriever {name!r}")


def build_arg_parser():
    ap = argparse.ArgumentParser(description="One robot's own runtime process")
    ap.add_argument("--robot", required=True); ap.add_argument("--pack", required=True); ap.add_argument("--ns", required=True)
    ap.add_argument("--world", required=True, help="host:port of the body backend service (symbolic world or physics bridge)")
    ap.add_argument("--state-dir", required=True); ap.add_argument("--agents", choices=["pinned", "llm", "cosmos"], default="pinned",
                    help="pinned/llm: recipe steps from the pack; cosmos: goal-level planning by Cosmos-Reason2 (no recipe)")
    ap.add_argument("--execution-mode", choices=["deployment", "privileged_evaluation"], default="deployment")
    ap.add_argument("--tick-s", type=float, default=1.0); ap.add_argument("--max-s", type=float, default=900)
    ap.add_argument("--retriever", choices=["graphrag", "recent"], default="graphrag",
                    help="planner memory retrieval (graphrag: query-relevant; recent: newest facts, protocol tests only)")
    return ap


def main(argv=None):
    a = build_arg_parser().parse_args(argv)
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
    from ..bodies.agentcanvas_body import AgentCanvasBody, register_backend
    register_backend("runtime_body", body)
    agent_body = AgentCanvasBody(a.robot, backend="runtime_body")
    agent_body.contract = dict(body.contract)
    agent_body.observe_full = body.observe_full
    agent_body.safe_stop = body.safe_stop
    pack = load_envpack(a.pack)
    validator = lambda kind, payload, refs: (("; ".join(H.validate_payload(pack, payload, known=set(canvas.g.entities) | set(canvas.g.regions))) or None)
                                             if payload.get("schema") else None)
    rt = RobotRuntime(a.robot, pack, HandoverLog(EventLog(store, a.ns, validator=validator)), canvas, agent_body, llm=llm, state_dir=a.state_dir, execution_mode=a.execution_mode,
                      say=lambda s: print(s, flush=True), retriever_factory=planning_retriever(a.retriever),
                      planning="goal" if a.agents == "cosmos" else "recipe")
    stop = {"v": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(v=True))
    rt.start()
    t0 = time.time()
    while not stop["v"] and time.time() - t0 < a.max_s:
        try:
            if rt.tick() in ("idle", "blocked"):
                rt.wait(a.tick_s)
        except Exception as e:                              # a robot's own error never stops the others; keep going
            rt.note("error", reason=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-1500:]); rt.wait(a.tick_s)
    rt.note("offline")


if __name__ == "__main__":
    main()
