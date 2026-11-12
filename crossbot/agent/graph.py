"""Per-robot agent as a LangGraph StateGraph. The same builder serves G1, the bimanual xArm-7 and Go2; only the
manifest (limits, primitives) and the body (AgentCanvas body graph or another Body) differ.

    observe -> retrieve -> plan -> [END if plan empty] -> act -> analyze -> remember -> [observe | END]

Memory: each robot writes to its LOCAL MemoryGraph and pushes to the SharedCanvas; retrieval runs GraphRAG over the
canvas (which includes everything pushed by every robot), optionally followed by MessyMem visual-evidence selection.
"""
from __future__ import annotations
import operator, time
from typing import Annotated, Any, Dict, List, Optional, TypedDict
from langgraph.graph import StateGraph, END
from ..memory.graph import MemoryGraph
from ..memory.canvas import SharedCanvas
from ..memory import analyzer as A
from ..memory.retriever import select_frames
from ..retrieval.graphrag import GraphRAGRetriever
from . import planner as P

MANIPULATION = {"pick", "place", "press", "open_door", "carry_tray", "handover", "swipe_left", "swipe_right"}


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


class RobotAgent:
    def __init__(self, manifest, body, canvas: SharedCanvas, llm, retriever: Optional[GraphRAGRetriever] = None,
                 local: Optional[MemoryGraph] = None, keyframes=None, top_k: int = 15, analyze_with_vlm: bool = True, clock=time.time):
        self.m, self.body, self.canvas, self.llm = manifest, body, canvas, llm
        self.local = local or MemoryGraph()
        self.retriever = retriever or GraphRAGRetriever()
        self.keyframes, self.k, self.analyze_vlm, self.clock = keyframes, top_k, analyze_with_vlm, clock
        self._indexed_n = -1

    def self_state(self) -> str:
        g, me = self.local, self.m.robot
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
        for f in obs.get("facts", []):
            self.local.assert_fact(**{**f, "t": f.get("t", t), "observer": self.m.robot})
        self.canvas.push(self.m.robot, self.local)
        return {"observation": {k: v for k, v in obs.items() if k not in ("facts", "entities")}}

    def retrieve(self, s: AgentState) -> AgentState:
        g = self.canvas.g
        if len(g.facts) != self._indexed_n:
            self.retriever.index(g); self._indexed_n = len(g.facts)
        q = s["goal"]
        if s.get("history") and not s["history"][-1].get("success"):
            q += f" (last attempt failed: {s['history'][-1].get('action')} {s['history'][-1].get('target')})"
        hits = self.retriever.search(q, self.clock(), self.k)
        facts = self.canvas.view_for([h.fact_id for h in hits], self.m)
        frames = select_frames(q, self.m.robot, g, [h.fact_id for h in hits], self.keyframes, self.llm) if self.keyframes is not None else []
        return {"facts": facts, "frames": frames}

    def plan(self, s: AgentState) -> AgentState:
        ledger = self.canvas.ledger.get(s.get("task_id") or "", {})
        prompt = P.build_prompt(self.m, s["goal"], s.get("history", []), s.get("facts", []), ledger, s.get("frames", []), self_state=self.self_state())
        imgs = [x for x in [s.get("observation", {}).get("image_path")] + [f.get("image_path") for f in s.get("frames", [])] if x]
        out = self.llm.json(prompt, images=imgs, kind="plan")
        plan = [p for p in out.get("plan", []) if isinstance(p, dict)]
        bad = [p for p in plan if p.get("action") not in self.m.primitives]
        plan = [p for p in plan if p.get("action") in self.m.primitives]          # never execute a skill this body lacks
        for u in out.get("ledger_updates", []) or []:
            if u.get("task") in self.canvas.ledger and u.get("step") in self.canvas.ledger[u["task"]]["steps"]:
                try:
                    self.canvas.ledger_update(u["task"], u["step"], u.get("status", "in_progress"), self.m.robot, u.get("evidence"))
                except ValueError as e:
                    out.setdefault("warnings", []).append(str(e))
        warn = list(out.get("warnings", [])) + [f"dropped unknown primitive {p.get('action')}" for p in bad]
        return {"plan": plan, "action": plan[0] if plan else None, "done": not plan, "warnings": warn}

    def act(self, s: AgentState) -> AgentState:
        return {"result": self.body.execute(s["action"]), "step": s.get("step", 0) + 1}

    def analyze(self, s: AgentState) -> AgentState:
        a, r, t = s["action"], s["result"] or {}, self.clock()
        for e in r.get("entities", []):
            self.local.add_entity(**e)
        if self.analyze_vlm and a.get("action") in MANIPULATION and r.get("frames"):
            res = self.llm.json(A.build_prompt(self.local, self.m, a["action"], a.get("target"), list(r["frames"]), r.get("force_n")),
                                images=[r["frames"][c] for c in r["frames"]], kind="analyze")
            entry = A.apply_analysis(self.local, res, self.m, a["action"], a.get("target"), t, r.get("force_n"), r.get("evidence"))
        else:
            entry = {"action": a["action"], "target": a.get("target"), "success": bool(r.get("success")), "failure_reason": r.get("failure_reason"), "t": t}
        for f in r.get("facts", []):                 # effects the body measured directly (e.g. object now on tray)
            self.local.assert_fact(**{**f, "t": f.get("t", t), "observer": self.m.robot, "source": "interaction"})
        # event record: robot did <event>; event -> target, outcome, next
        ev = f"ev_{self.m.robot}_{int(t * 1000)}_{s.get('step', 0)}"
        label = f"{self.m.robot} {a['action']} {a.get('target') or ''}".strip() + f" at {time.strftime('%H:%M', time.localtime(t))}"
        self.local.add_entity(ev, "event", label, [a["action"]], {"robot": self.m.robot, "outcome": "success" if entry["success"] else "failed"}, t)
        self.local.assert_fact(self.m.robot, "did", ev, t, observer=self.m.robot, source="interaction", evidence=r.get("evidence", []))
        if a.get("target") and a["target"] in self.local.entities:
            self.local.assert_fact(ev, "target", a["target"], t, observer=self.m.robot, source="interaction")
        self.local.assert_fact(ev, "outcome", "success" if entry["success"] else (entry.get("failure_reason") or "failed"), t, observer=self.m.robot, source="interaction")
        if s.get("last_event"):
            self.local.assert_fact(s["last_event"], "next", ev, t, observer=self.m.robot, source="interaction")
        return {"history": [entry], "last_event": ev}

    def remember(self, s: AgentState) -> AgentState:
        self.canvas.push(self.m.robot, self.local)
        return {}

    # ---------------- graph ----------------
    def build(self, checkpointer=None):
        g = StateGraph(AgentState)
        for name in ("observe", "retrieve", "plan", "act", "analyze", "remember"):
            g.add_node(name, getattr(self, name))
        g.set_entry_point("observe")
        g.add_edge("observe", "retrieve"); g.add_edge("retrieve", "plan")
        g.add_conditional_edges("plan", lambda s: END if s.get("done") else "act", {END: END, "act": "act"})
        g.add_edge("act", "analyze"); g.add_edge("analyze", "remember")
        g.add_conditional_edges("remember", lambda s: END if s.get("step", 0) >= s.get("max_steps", 20) else "observe", {END: END, "observe": "observe"})
        return g.compile(checkpointer=checkpointer)

    def run(self, goal: str, task_id: Optional[str] = None, max_steps: int = 20, checkpointer=None, thread_id: Optional[str] = None) -> AgentState:
        app = self.build(checkpointer)
        cfg = {"recursion_limit": 8 * max_steps + 20}
        if checkpointer is not None:
            cfg["configurable"] = {"thread_id": thread_id or f"{self.m.robot}:{goal}"}
        return app.invoke({"goal": goal, "task_id": task_id, "step": 0, "max_steps": max_steps, "history": [], "warnings": []}, cfg)
