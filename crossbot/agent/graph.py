"""Per-robot agent as a LangGraph StateGraph. The same builder serves G1, the bimanual xArm-7 and Go2; only the
manifest (limits, primitives) and the body (AgentCanvas body graph or another Body) differ.

    observe -> retrieve -> plan -> [END if plan empty] -> guard -> act -> analyze -> remember -> assess -> [observe | END]
                                                         guard -> (suppressed) remember / (escalated) END

guard (issue #12) runs in code before the body executes anything: it refuses placements on entities the shared memory
marks as non-support surfaces (crossbot.core.support) and suppresses retries of actions that already failed while
nothing relevant changed (crossbot.agent.retry). assess updates the retry counters after every attempt and ends the run
with the explicit terminal outcome "escalated" when the robot is stuck. run() returns outcome in
{"completed", "escalated", "step_limit"}.

Memory: each robot writes to its LOCAL MemoryGraph and pushes to the SharedCanvas; retrieval runs GraphRAG over the
canvas (which includes everything pushed by every robot), optionally followed by MessyMem visual-evidence selection.

Paper strategies S10/S11 (docs/strategies/plan.md); defaults reproduce main exactly:
  replan="every_step"  (default) plan node calls the planner every step and executes only the first step;
  replan="progress"    the planner's whole plan is queued and executed in order; the planner is called again only on a
                       progress trigger: initial, plan exhausted, last step failed / not executed, or the world facts about
                       the robot, the goal's entities and the remaining steps' entities changed since the last own action;
  replan="detector"    progress-triggered, plus a short completion-detector call after every successful action that stops
                       the run (completion="detector") only when it cites current memory facts showing the goal holds.
  memory_mode="facts"     (default) retrieved facts JSON in the planner prompt;
  memory_mode="reference" an LLM first writes a short reference from the retrieved facts; the planner sees only that text;
  memory_mode="none"      no retrieval, no facts, no ledger, no memory frames (own state and own history remain).
"""
from __future__ import annotations
import json, operator, re, time
from typing import Annotated, Any, Dict, List, Optional, TypedDict
from langgraph.graph import StateGraph, END
from ..memory.graph import MemoryGraph
from ..memory.canvas import SharedCanvas
from ..memory import analyzer as A
from ..memory.retriever import select_frames
from ..retrieval.graphrag import GraphRAGRetriever
from ..memory.view import filtered_view
from . import planner as P
from .retry import RetryGuard, RetryPolicy, new_state, relevant_entities, state_digest

REPLAN_MODES = ("every_step", "progress", "detector")
MEMORY_MODES = ("facts", "reference", "none")

MANIPULATION = {"pick", "place", "press", "open_door", "carry_tray", "handover", "swipe_left", "swipe_right"}
PLACE_ACTIONS = {"place"}          # actions whose target must be a support surface (catalog skill place)
RELEASE = {"blocked", "released", "done_verified", "failed"}


def ledger_refusal(step: Dict[str, Any], robot: str, status: str) -> Optional[str]:
    """Each robot reports only its OWN execution (distributed contract, 2026-11-12): a robot may not mark a step that
    another robot has claimed (last in_progress, not yet released), nor change a step another robot verified. The
    claimant alone reports done/blocked; a recipient verifies and claims a handed-over step itself."""
    claimant, verifier = None, None
    for h in step.get("history", []):
        st, by = h.get("status"), h.get("robot")
        if st == "in_progress":
            claimant = by
        elif st in RELEASE and by == claimant:
            claimant = None
        if st == "done_verified":
            verifier = by
        elif by == verifier:
            verifier = None
    if step.get("status") == "done_verified" and verifier not in (None, robot):
        return f"step already verified by {verifier}; {robot} cannot change it"
    if claimant not in (None, robot):
        return f"step is claimed by {claimant}; only {claimant} can report its execution ({robot} tried {status})"
    return None


class AgentState(TypedDict, total=False):
    goal: str
    task_id: Optional[str]
    step: int
    max_steps: int
    observation: Dict[str, Any]
    facts: List[Dict[str, Any]]
    frames: List[Dict[str, Any]]
    plan: List[Dict[str, Any]]
    action: Optional[Dict[str, Any]]
    result: Optional[Dict[str, Any]]
    history: Annotated[List[Dict[str, Any]], operator.add]
    last_event: Optional[str]
    done: bool
    warnings: Annotated[List[str], operator.add]
    retry: Dict[str, Any]
    suppressed: bool
    escalation: Optional[Dict[str, Any]]
    capability: Dict[str, Any]          # S9 capability view of the last retrieval (dropped facts, labels); absent by default
    # S10/S11 (non-default modes only)
    queue: List[Dict[str, Any]]
    watch: Dict[str, Any]
    completion: Optional[str]
    replans: Annotated[List[Dict[str, Any]], operator.add]


def _privileged_body(body, depth: int = 6) -> bool:
    """True when the body or any wrapped body (ActuatorGate -> GuardedBody -> adapter) declares a privileged contract."""
    seen = set()
    while body is not None and depth > 0 and id(body) not in seen:
        seen.add(id(body)); depth -= 1
        c = getattr(body, "contract", None)
        if isinstance(c, dict) and c.get("privileged"):
            return True
        body = getattr(body, "b", None) or getattr(body, "body", None) or getattr(body, "inner", None)
    return False


class RobotAgent:
    def __init__(self, manifest, body, canvas: SharedCanvas, llm, retriever: Optional[GraphRAGRetriever] = None,
                 local: Optional[MemoryGraph] = None, keyframes=None, top_k: int = 15, analyze_with_vlm: bool = True, clock=time.time,
                 retry_policy: Optional[RetryPolicy] = None, place_actions=PLACE_ACTIONS, memory_filter=None, checkpointer=None, capability=None,
                 replan: str = "every_step", memory_mode: str = "facts", detector_llm=None, reference_llm=None,
                 prompt_rules: str = P.DEFAULT_RULES):
        if replan not in REPLAN_MODES:
            raise ValueError(f"replan must be one of {REPLAN_MODES}, got {replan!r}")
        if memory_mode not in MEMORY_MODES:
            raise ValueError(f"memory_mode must be one of {MEMORY_MODES}, got {memory_mode!r}")
        self.m, self.body, self.canvas, self.llm = manifest, body, canvas, llm
        # MemoryFilter for what planning may read (retrieval, self state). None = unfiltered (labelled research /
        # symbolic evaluation tools such as TaskRunner); RobotRuntime passes MemoryFilter.deployment() in deployment.
        self.memory_filter = memory_filter
        self._view_key = None
        self.capability = capability        # crossbot.retrieval.capability.CapabilityView (paper strategy S9); None = main
        if prompt_rules not in P.RULES:
            raise ValueError(f"prompt_rules must be one of {tuple(P.RULES)}, got {prompt_rules!r}")
        self.replan, self.memory_mode, self.prompt_rules = replan, memory_mode, prompt_rules
        self.detector_llm, self.reference_llm = detector_llm or llm, reference_llm or llm
        self.llm_calls: Dict[str, int] = {}
        self._ref_cache: Dict[Any, str] = {}
        self.local = local or MemoryGraph()
        self.retriever = retriever or GraphRAGRetriever()
        self.keyframes, self.k, self.analyze_vlm, self.clock = keyframes, top_k, analyze_with_vlm, clock
        self._indexed_n = -1
        self.guard_policy = RetryGuard(retry_policy)
        self.place_actions = set(place_actions)
        self.checkpointer = checkpointer          # durable LangGraph checkpointer (see run / open_checkpointer)
        self.last_resume: Optional[Dict[str, Any]] = None

    def _view(self, g):
        return filtered_view(g, self.memory_filter, now=self.clock() + 1.0) if self.memory_filter is not None else g

    def self_state(self) -> str:
        g, me = self._view(self.local), self.m.robot
        loc = g.current(me, "located_in")
        held = [f.subject for f in g.facts.values() if f.predicate == "held_by" and f.obj == me and f.valid_to is None]
        near = g.current(me, "near")
        where = (f"in {g.name(loc.obj)} [{loc.obj}]" if loc else "location unknown") + (f", next to {g.name(near.obj)} [{near.obj}]" if near else "")
        return where + "; holding " + (", ".join(f"{g.name(h)} [{h}]" for h in held) if held else "nothing")

    # ---------------- nodes ----------------
    def observe(self, s: AgentState) -> AgentState:
        obs = self.body.observe()
        t = self.clock()
        for e in obs.get("entities", []):
            self.local.add_entity(**e)
        # Provenance is preserved, never defaulted to perception: a privileged adapter's facts are privileged_sim
        # (as GuardedBody.ingest writes them); otherwise the fact's or the observation's own source; else 'unknown'.
        privileged = _privileged_body(self.body)
        for f in obs.get("facts", []):
            src = "privileged_sim" if privileged else (f.get("source") or obs.get("source") or "unknown")
            self.local.assert_fact(**{**f, "t": f.get("t", t), "observer": self.m.robot, "source": src})
        self.canvas.push(self.m.robot, self.local)
        return {"observation": {k: v for k, v in obs.items() if k not in ("facts", "entities")}}

    def retrieve(self, s: AgentState) -> AgentState:
        if self.memory_mode == "none":                       # S11 'no memory': nothing retrieved, nothing shown
            return {"facts": [], "frames": []}
        g = self._view(self.canvas.g)                 # planning retrieval reads only admitted evidence (graph walk included)
        key = (id(self.canvas.g), len(self.canvas.g.facts), len(g.facts))
        if key != self._view_key or len(g.facts) != self._indexed_n:
            self.retriever.index(g); self._indexed_n = len(g.facts); self._view_key = key
        q = s["goal"]
        if s.get("history") and not s["history"][-1].get("success"):
            q += f" (last attempt failed: {s['history'][-1].get('action')} {s['history'][-1].get('target')})"
        cv = self.capability
        if cv is None or not (cv.filter_on or cv.labels_on):
            hits = self.retriever.search(q, self.clock(), self.k)
            facts = self.canvas.view_for([h.fact_id for h in hits], self.m)
            frames = select_frames(q, self.m.robot, g, [h.fact_id for h in hits], self.keyframes, self.llm) if self.keyframes is not None else []
            return {"facts": facts, "frames": frames}
        ids = [h.fact_id for h in self.retriever.search(q, self.clock(), self.k * (cv.overfetch if cv.filter_on else 1))]
        kept, dropped = cv.filter(g, ids, self.k) if cv.filter_on else (ids[:self.k], [])
        labels = cv.labels(g, kept, s["goal"]) if cv.labels_on else []
        facts = labels + self.canvas.view_for(kept, self.m)        # per-body labels first, then the retrieved facts
        frames = select_frames(q, self.m.robot, g, kept, self.keyframes, self.llm) if self.keyframes is not None else []
        return {"facts": facts, "frames": frames, "capability": {"condition": cv.condition, "dropped": dropped, "labels": len(labels)}}

    def plan(self, s: AgentState) -> AgentState:
        if self.replan == "every_step":
            return self._plan_call(s)
        return self._plan_queued(s)

    def _plan_call(self, s: AgentState) -> AgentState:
        ledger = self.canvas.ledger.get(s.get("task_id") or "", {}) if self.memory_mode != "none" else {}
        kw = {} if self.prompt_rules == P.DEFAULT_RULES else {"rules": self.prompt_rules}
        if self.replan != "every_step":
            kw["loop_note"] = P.LOOP_NOTE_QUEUED
        if self.memory_mode == "reference":
            kw["memory_text"] = self._reference(s)
        prompt = P.build_prompt(self.m, s["goal"], s.get("history", []), s.get("facts", []), ledger, s.get("frames", []), self_state=self.self_state(), **kw)
        imgs = [x for x in [s.get("observation", {}).get("image_path")] + [f.get("image_path") for f in s.get("frames", [])] if x]
        self.llm_calls["plan"] = self.llm_calls.get("plan", 0) + 1
        out = self.llm.json(prompt, images=imgs, kind="plan")
        plan = [p for p in out.get("plan", []) if isinstance(p, dict)]
        bad = [p for p in plan if p.get("action") not in self.m.primitives]
        plan = [p for p in plan if p.get("action") in self.m.primitives]          # never execute a skill this body lacks
        for u in out.get("ledger_updates", []) or []:
            if u.get("task") in self.canvas.ledger and u.get("step") in self.canvas.ledger[u["task"]]["steps"]:
                why = ledger_refusal(self.canvas.ledger[u["task"]]["steps"][u["step"]], self.m.robot, u.get("status", "in_progress"))
                if why:
                    out.setdefault("warnings", []).append(f"ledger update refused for {u['task']}/{u['step']}: {why}")
                    continue
                try:
                    self.canvas.ledger_update(u["task"], u["step"], u.get("status", "in_progress"), self.m.robot, u.get("evidence"))
                except ValueError as e:
                    out.setdefault("warnings", []).append(str(e))
        warn = list(out.get("warnings", [])) + [f"dropped unknown primitive {p.get('action')}" for p in bad]
        return {"plan": plan, "action": plan[0] if plan else None, "done": not plan, "warnings": warn}

    # ---------------- S10: progress-triggered replanning and completion detector ----------------
    def _known(self) -> set:
        return set(self.local.entities) | set(self.canvas.g.entities)

    def _watch_entities(self, goal: str, queue: List[Dict[str, Any]]) -> List[str]:
        known = self._known()
        ents = {self.m.robot} | {t for t in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", goal or "") if t in known}
        for a in queue:
            ents |= relevant_entities(self.m.robot, a, known)
        return sorted(ents)

    def _watch_digest(self, ents: List[str]) -> str:
        return state_digest((self.local, self.canvas.g), set(ents))

    def _plan_queued(self, s: AgentState) -> AgentState:
        hist = s.get("history") or []
        last = hist[-1] if hist else None
        step = s.get("step", 0)
        if self.replan == "detector" and last and last.get("success") and not last.get("suppressed"):
            done, info = self._detect(s)
            if done:
                return {"plan": [], "action": None, "done": True, "queue": [], "completion": "detector",
                        "replans": [{"step": step, "event": "detector_done", **info}], "warnings": []}
        queue = [a for a in (s.get("queue") or []) if isinstance(a, dict)]
        reason = None
        if not queue:
            reason = "initial" if not hist else "plan_exhausted"
        elif last is not None and not last.get("success"):
            reason = "not_executed" if last.get("suppressed") else "failed"
        else:
            w = s.get("watch") or {}
            if w.get("ents") and self._watch_digest(w["ents"]) != w.get("digest"):
                reason = "state_changed"
        if reason is None:                                   # no trigger: execute the next queued step, no planner call
            a = queue.pop(0)
            return {"plan": [a] + queue, "action": a, "done": False, "queue": queue, "warnings": []}
        out = self._plan_call(s)
        plan = out["plan"]
        out["queue"] = plan[1:]
        out["replans"] = [{"step": step, "event": "planner_call", "reason": reason, "plan_len": len(plan)}]
        if out["done"]:
            out["completion"] = "planner_empty"
        return out

    def _detect(self, s: AgentState):
        """Completion detector: done only with cited, shown, current fact ids (facts mode); reference/none modes have no
        ids to cite, so their verdict is taken as given and reported as unevidenced."""
        mem = self._reference(s) if self.memory_mode == "reference" else None
        prompt = P.build_completion_prompt(self.m, s["goal"], s.get("history", []), s.get("facts", []), self_state=self.self_state(), memory_text=mem)
        self.llm_calls["complete"] = self.llm_calls.get("complete", 0) + 1
        out = self.detector_llm.json(prompt, images=[], kind="complete")
        claimed = out.get("done") is True or str(out.get("done")).lower() == "true"
        cited = [str(x) for x in (out.get("evidence") or []) if isinstance(x, (str, int))]
        if self.memory_mode != "facts":
            return claimed, {"claimed": claimed, "evidence": cited, "evidenced": False, "missing": out.get("missing")}
        shown = {f.get("fact"): f for f in (s.get("facts") or [])}
        valid = [x for x in cited if x in shown and shown[x].get("current") is not False]
        return claimed and bool(valid), {"claimed": claimed, "evidence": valid, "invalid_evidence": [x for x in cited if x not in valid],
                                         "evidenced": bool(valid), "missing": out.get("missing")}

    # ---------------- S11: generated reference ----------------
    def _reference(self, s: AgentState) -> str:
        facts = s.get("facts") or []
        key = (s.get("goal"), tuple((f.get("fact"), f.get("current")) for f in facts))
        if key not in self._ref_cache:
            self.llm_calls["reference"] = self.llm_calls.get("reference", 0) + 1
            out = self.reference_llm.json(P.build_reference_prompt(self.m, s["goal"], facts), images=[], kind="reference")
            ref = out.get("reference")
            self._ref_cache[key] = ref if isinstance(ref, str) else json.dumps(ref, default=str)
        return self._ref_cache[key]

    def act(self, s: AgentState) -> AgentState:
        return {"result": self.body.execute(s["action"]), "step": s.get("step", 0) + 1}

    def _interaction_source(self) -> str:
        """Provenance of what the robot learns by acting: measured interaction on a real/unprivileged body; simulator
        outcomes (privileged backend) are privileged_sim, never interaction."""
        return "privileged_sim" if _privileged_body(self.body) else "interaction"

    def analyze(self, s: AgentState) -> AgentState:
        a, r, t = s["action"], s["result"] or {}, self.clock()
        src = self._interaction_source()
        for e in r.get("entities", []):
            self.local.add_entity(**e)
        if self.analyze_vlm and a.get("action") in MANIPULATION and r.get("frames"):
            res = self.llm.json(A.build_prompt(self.local, self.m, a["action"], a.get("target"), list(r["frames"]), r.get("force_n")),
                                images=[r["frames"][c] for c in r["frames"]], kind="analyze")
            entry = A.apply_analysis(self.local, res, self.m, a["action"], a.get("target"), t, r.get("force_n"), r.get("evidence"), source=src)
        else:
            entry = {"action": a["action"], "target": a.get("target"), "success": bool(r.get("success")), "failure_reason": r.get("failure_reason"), "t": t}
        # outcome qualifiers the runtime's fallback/replay rules read from the history (e2e E1: they were dropped here, so
        # an ambiguous primary still triggered the fallback and low confidence never did)
        for k in ("ambiguous", "stale", "not_executed", "confidence", "cmd_id"):
            if r.get(k) is not None and k not in entry:
                entry[k] = r[k]
        for f in r.get("facts", []):                 # effects the body measured directly (e.g. object now on tray)
            # body-reported effects: privileged -> privileged_sim; else the result's own source, else interaction (the
            # body measured them while executing this robot's command)
            self.local.assert_fact(**{**f, "t": f.get("t", t), "observer": self.m.robot,
                                      "source": src if src == "privileged_sim" else (f.get("source") or src)})
        # event record: robot did <event>; event -> target, outcome, next
        ev = f"ev_{self.m.robot}_{int(t * 1000)}_{s.get('step', 0)}"
        label = f"{self.m.robot} {a['action']} {a.get('target') or ''}".strip() + f" at {time.strftime('%H:%M', time.localtime(t))}"
        self.local.add_entity(ev, "event", label, [a["action"]], {"robot": self.m.robot, "outcome": "success" if entry["success"] else "failed"}, t)
        self.local.assert_fact(self.m.robot, "did", ev, t, observer=self.m.robot, source=src, evidence=r.get("evidence", []))
        if isinstance(a.get("target"), str) and a["target"] in self.local.entities:   # survey's first param is a list
            self.local.assert_fact(ev, "target", a["target"], t, observer=self.m.robot, source=src)
        self.local.assert_fact(ev, "outcome", "success" if entry["success"] else (entry.get("failure_reason") or "failed"), t, observer=self.m.robot, source=src)
        if s.get("last_event"):
            self.local.assert_fact(s["last_event"], "next", ev, t, observer=self.m.robot, source=src)
        return {"history": [entry], "last_event": ev}

    def remember(self, s: AgentState) -> AgentState:
        self.canvas.push(self.m.robot, self.local)
        if self.replan == "every_step":
            return {}
        ents = self._watch_entities(s.get("goal", ""), s.get("queue") or [])   # snapshot after the robot's own action
        return {"watch": {"ents": ents, "digest": self._watch_digest(ents)}}

    # ---------------- issue #12: retry suppression and placement validation ----------------
    def _entity(self, eid):
        for g in (self.local, self.canvas.g):
            e = g.entities.get(eid) if eid else None
            if e is not None:
                return e
        return None

    def _digest(self, action: Dict[str, Any], reason: Optional[str]) -> str:
        known = set(self.local.entities) | set(self.canvas.g.entities)
        return state_digest((self.local, self.canvas.g), relevant_entities(self.m.robot, action, known, reason))

    def placement_refusal(self, action: Dict[str, Any]) -> Optional[str]:
        """Refuse a placement before execution when memory SAYS the target is not a support surface (explicit
        support=false from the env pack / perception). Unknown targets are left to the body, which checks again."""
        if action.get("action") not in self.place_actions:
            return None
        args = action.get("args") or {}
        # catalog form place(object, target): the step target is the object and args.target the surface;
        # short form (no args.target): the step target is the surface
        surface = args.get("target") if isinstance(args.get("target"), str) else action.get("target")
        e = self._entity(surface) if isinstance(surface, str) and surface else None
        if e is not None and e.attrs.get("support") is False:
            return f"{surface} ({e.type}) is not a support surface according to memory (support=false); choose a surface that supports objects"
        return None

    def guard(self, s: AgentState) -> AgentState:
        a = s["action"]
        why = self.placement_refusal(a)
        st = s.get("retry") or new_state()
        if why is None:
            ok, why, st = self.guard_policy.check(st, a, lambda reason: self._digest(a, reason))
            if ok:
                return {"retry": st, "suppressed": False}
            kind = "suppressed"
        else:
            kind = "refused"
        t = self.clock()
        entry = {"action": a["action"], "target": a.get("target"), "success": False, "suppressed": True,
                 "failure_reason": f"not executed ({kind}): {why}", "t": t}
        st, esc = self.guard_policy.record(st, a, False, entry["failure_reason"], self._digest(a, why), suppressed=True)
        out = {"history": [entry], "retry": st, "suppressed": True, "step": s.get("step", 0) + 1,
               "warnings": [f"{self.m.robot}: {entry['failure_reason']}"]}
        if esc:
            out["escalation"] = self._escalate(s, a, esc, t)
        return out

    def assess(self, s: AgentState) -> AgentState:
        a, h = s["action"], (s.get("history") or [{}])[-1]
        reason = h.get("failure_reason")
        st, esc = self.guard_policy.record(s.get("retry") or new_state(), a, bool(h.get("success")), reason, self._digest(a, reason))
        out: Dict[str, Any] = {"retry": st}
        if esc:
            out["escalation"] = self._escalate(s, a, esc, self.clock())
        return out

    def _escalate(self, s: AgentState, a: Dict[str, Any], reason: str, t: float) -> Dict[str, Any]:
        """Terminal outcome: stop, record why in memory so the planner/team (or a human) can take over."""
        fails = [h for h in (s.get("history") or []) if not h.get("success")][-3:]
        esc = {"robot": self.m.robot, "goal": s.get("goal"), "task_id": s.get("task_id"), "reason": reason,
               "last_action": {"action": a.get("action"), "target": a.get("target"), "args": a.get("args") or {}},
               "recent_failures": [h.get("failure_reason") for h in fails], "step": s.get("step", 0),
               "needs": "replanning by the task layer, another robot, or a human operator"}
        ev = f"ev_{self.m.robot}_{int(t * 1000)}_escalated"
        self.local.add_entity(ev, "event", f"{self.m.robot} escalated: {s.get('goal')}"[:200], ["escalation"],
                              {"robot": self.m.robot, "outcome": "escalated"}, t)
        self.local.assert_fact(self.m.robot, "did", ev, t, observer=self.m.robot, source="interaction")
        self.local.assert_fact(ev, "outcome", "escalated: " + reason[:300], t, observer=self.m.robot, source="interaction")
        if s.get("last_event"):
            self.local.assert_fact(s["last_event"], "next", ev, t, observer=self.m.robot, source="interaction")
        self.canvas.push(self.m.robot, self.local)
        return esc

    # ---------------- graph ----------------
    def build(self, checkpointer=None):
        g = StateGraph(AgentState)
        for name in ("observe", "retrieve", "plan", "guard", "act", "analyze", "remember", "assess"):
            g.add_node(name, getattr(self, name))
        g.set_entry_point("observe")
        g.add_edge("observe", "retrieve"); g.add_edge("retrieve", "plan")
        g.add_conditional_edges("plan", lambda s: END if s.get("done") else "guard", {END: END, "guard": "guard"})
        g.add_conditional_edges("guard", lambda s: END if s.get("escalation") else ("remember" if s.get("suppressed") else "act"),
                                {END: END, "remember": "remember", "act": "act"})
        g.add_edge("act", "analyze"); g.add_edge("analyze", "remember")
        nxt = lambda s: END if (s.get("escalation") or s.get("step", 0) >= s.get("max_steps", 20)) else "observe"
        g.add_conditional_edges("remember", lambda s: nxt(s) if s.get("suppressed") else "assess",   # suppressed: already counted
                                {END: END, "observe": "observe", "assess": "assess"})
        g.add_conditional_edges("assess", nxt, {END: END, "observe": "observe"})
        return g.compile(checkpointer=checkpointer)

    def run(self, goal: str, task_id: Optional[str] = None, max_steps: int = 20, checkpointer=None, thread_id: Optional[str] = None) -> AgentState:
        """Run the agent on `goal`. With a checkpointer (argument, else self.checkpointer) every super-step is persisted
        under thread_id (default: robot | task | goal digest). If that thread already has a checkpoint (a previous
        process died, or the same thread is run again) the run CONTINUES ITS STATE instead of starting blank:
          * an escalated thread stays escalated: nothing executes, the stored escalation is returned;
          * otherwise retry counters, history, step count, warnings and last event are restored and a new pass starts at
            `observe`: a node that was in flight when the process died (e.g. `act`) is never replayed, the next action
            goes through plan and guard again, so suppression counts every failure from before the restart.
        Without a checkpointer behaviour is unchanged."""
        cp = checkpointer if checkpointer is not None else self.checkpointer
        app = self.build(cp)
        cfg = {"recursion_limit": 10 * max_steps + 20}
        fresh = {"goal": goal, "task_id": task_id, "step": 0, "max_steps": max_steps, "history": [], "warnings": [],
                 "retry": new_state(), "suppressed": False, "escalation": None}
        default = self.replan == "every_step" and self.memory_mode == "facts" and self.prompt_rules == P.DEFAULT_RULES
        self.llm_calls = {}
        if not default:                     # S10/S11 non-default modes (strategy-plan)
            fresh.update(queue=[], watch={}, completion=None, replans=[])
        self.last_resume = None
        if cp is not None:
            tid = thread_id or default_thread_id(self.m.robot, goal, task_id)
            cfg["configurable"] = {"thread_id": tid}
            snap = app.get_state(cfg)
            prev = dict(snap.values or {}) if snap is not None else {}
            if prev:
                self.last_resume = {"thread_id": tid, "pending": list(snap.next or ()), "step": prev.get("step", 0),
                                    "escalated": bool(prev.get("escalation")), "n_history": len(prev.get("history") or [])}
                if prev.get("escalation"):
                    prev["outcome"] = "escalated"
                    return prev
                # reducers: history / warnings are appended (empty input keeps the stored lists); the rest overwrites
                # with the stored values. Invoking with input starts at the entry node; pending tasks are dropped.
                fresh = {**fresh, "history": [], "warnings": [], "step": int(prev.get("step") or 0),
                         "retry": prev.get("retry") or new_state(), "last_event": prev.get("last_event"), "done": False}
        # durability="sync": each super-step's checkpoint is committed before the next step starts (the default "async"
        # mode can lose the last steps when the process dies, which is exactly the case checkpoints are for)
        out = app.invoke(fresh, cfg, durability="sync") if cp is not None else app.invoke(fresh, cfg)
        out["outcome"] = "escalated" if out.get("escalation") else ("completed" if out.get("done") else "step_limit")
        # Integration: annotated in every mode (the strategy harness also runs every_step + e2e_v3, now the default)
        if out.get("done") and not out.get("completion"):
            out["completion"] = "planner_empty"
        out["llm_calls"] = dict(self.llm_calls)
        out["config"] = {"replan": self.replan, "memory_mode": self.memory_mode, "prompt_rules": self.prompt_rules}
        return out


def default_thread_id(robot: str, goal: str, task_id: Optional[str] = None) -> str:
    import hashlib as _h
    return f"{robot}|{task_id or '-'}|{_h.sha1(goal.encode()).hexdigest()[:16]}"


def open_checkpointer(path):
    """Durable robot-local LangGraph checkpointer: the official SqliteSaver (langgraph-checkpoint-sqlite) on a WAL-mode
    SQLite file. Robot-local on purpose (BRIEF / runtime docstring: cursor, active task and agent history live in
    state_dir/<robot> and are never shared): it keeps working when the shared Neo4j or the network is down, has a single
    writer (the robot's process), and survives process restarts; the shared memory canvas stays world knowledge only."""
    import sqlite3
    from pathlib import Path
    from langgraph.checkpoint.sqlite import SqliteSaver
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(p), check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL"); conn.execute("PRAGMA synchronous=FULL")
    saver = SqliteSaver(conn)
    saver.setup()
    return saver
