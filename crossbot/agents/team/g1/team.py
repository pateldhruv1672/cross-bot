"""The G1 team graph: one parent LangGraph StateGraph whose nodes are the five agents (compiled subgraphs) plus three
plain nodes for the robot's interfaces (handover log, skill layer, waiting).

    START -> memory_audit(sense) -> planner --Command--> safety --Command--> handover | navigation | skill | planner(veto)
                                          \--> wait -> memory_audit            navigation/skill -> post_step
    post_step --Send--> memory_audit(after_step) || tray_verifier  -> planner         handover -> memory_audit | END

Shared memory and the handover log are the only links to other robots. Robot-local: LangGraph checkpoints (SQLite) and
the Store (audit and tray records, namespace ("robot", <id>, ...)). The parallel branch after a skill uses Send."""
from __future__ import annotations

import threading
import time
from typing import Any, Dict, Optional

from langgraph.graph import END, START, StateGraph
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command, Send

from crossbot.tasks import handover as H

from . import memory as M
from . import skills as S
from .agents import memory_audit, navigation, planner, safety, tray_verifier
from .rules import G1Limits
from .state import G1State, msg


class Heartbeat:
    """Renews an accepted claim (progress events) so a long carry never loses the lease; stops on complete / fail."""
    def __init__(self, ctx, task: Dict[str, Any], lease_s: float):
        self.ctx, self.task, self.lease_s, self.stop, self.lost = ctx, task, lease_s, threading.Event(), None
        self.th = threading.Thread(target=self._run, daemon=True); self.th.start()

    def _run(self):
        while not self.stop.wait(max(1.0, self.lease_s / 3)):
            try:
                self.ctx.log.progress(self.task["id"], self.ctx.me, self.task["token"], lease_s=self.lease_s, payload={"heartbeat": True})
            except Exception as e:
                self.lost = str(e); return

    def end(self):
        self.stop.set(); self.th.join(timeout=2)


def build(ctx, checkpointer=None, store=None, limits: Optional[G1Limits] = None):
    limits = limits or G1Limits.from_resume(ctx.resume)
    hb: Dict[str, Heartbeat] = {}

    def save_local(phase, task):
        ctx.state.d["team_phase"], ctx.state.d["team_task"] = phase, task
        ctx.state.save()

    # ---------------- handover log (protocol transitions; Safety already allowed them) ----------------
    def handover(state: G1State):
        d, task, phase = state.get("decision") or {}, dict(state.get("task") or {}), state.get("phase") or "idle"
        a, now = d.get("action"), time.time()
        rec = {"id": f"ho-{time.time_ns()}", "agent": "handover", "action": a, "task": d.get("task") or task.get("id")}
        if a == "claim":
            offer = next(o for o in state.get("offers") or [] if o["task"] == d["task"])
            k = ctx.pack.handovers[offer["kind"]]
            token = ctx.claim(offer["task"], k.lease_s)
            ctx.note("handover", "claim", task=offer["task"], ok=bool(token))
            if not token:
                return Command(goto="memory_audit", update={"history": [{**rec, "ok": False, "reason": "claim refused (taken or not offered)"}],
                                                            "notes": [msg("handover", f"claim of {offer['task']} refused by the log")]})
            task = {"id": offer["task"], "kind": offer["kind"], "token": token, "params": dict(offer["params"]), "env": {},
                    "claimed_at": now, "lease_s": float(k.lease_s), "payload_refs": list((offer.get("params") or {}).values())}
            save_local("claimed", task)
            return Command(goto="memory_audit", update={"phase": "claimed", "task": task, "offers": [], "history": [{**rec, "ok": True}]})
        k = ctx.pack.handovers[task["kind"]]
        if a == "accept":
            ctx.refresh()
            res = M.freshness_check(ctx.mem(), k.preconditions, task["params"], k.freshness_s, block_g=ctx.canvas.g)
            if not res.ok:                                   # memory changed between Safety and now: do not accept
                return Command(goto="memory_audit", update={"history": [{**rec, "ok": False, "reason": "; ".join(res.missing + res.stale)}]})
            ctx.log.ack(task["id"], ctx.me, task["token"], payload={"preconditions_checked": res.checked, "env": res.env, "checked_at": now,
                                                                     "agent": "g1-langgraph-team"},
                        lease_s=k.lease_s, event_id=f"{task['id']}:ack:{ctx.me}:{task['token']}")
            task.update(env=dict(res.env), accepted_at=now)
            hb[task["id"]] = Heartbeat(ctx, task, k.lease_s)
            save_local("accepted", task)
            ctx.note("handover", "accept", task=task["id"], reason=f"env {res.env}")
            return Command(goto="memory_audit", update={"phase": "accepted", "task": task, "history": [{**rec, "ok": True, "params": res.env}]})
        if a == "request_observation":
            params = H.subst(dict(d.get("params") or {}), {**task["params"], **(task.get("env") or {})})
            tid = ctx.offer(d["kind"], params, cause=task["id"], vouched=[v for v in task["params"].values() if isinstance(v, str)])
            task["requested"] = {"task": tid, "kind": d["kind"], "params": params, "at": now}
            save_local(phase, task)
            ctx.note("handover", "request_observation", task=tid, params=params)
            return Command(goto="memory_audit", update={"task": task, "history": [{**rec, "ok": True, "params": params, "task": tid}]})
        if a == "complete":
            ctx.refresh()
            res = M.freshness_check(ctx.mem(), k.success, {**task["params"], **(task.get("env") or {})}, {}, block_g=ctx.canvas.g)
            if not res.ok:
                return Command(goto="memory_audit", update={"history": [{**rec, "ok": False, "reason": "; ".join(res.missing)}]})
            ev = sorted({fid for c in res.checked for fid in c["fact_ids"][:1]})
            if task["id"] in hb:
                hb.pop(task["id"]).end()
            ctx.log.complete(task["id"], ctx.me, task["token"], outcome={"success": res.checked, "env": res.env, "agent": "g1-langgraph-team"},
                             evidence=ev, event_id=f"{task['id']}:complete:{ctx.me}")
            env = {**task["params"], **(task.get("env") or {}), **res.env}
            for e in k.emits:                                # follow-on events of the task kind (e.g. delivered)
                r2 = H.check_atoms(ctx.mem(), e.when, env, time.time(), block_g=ctx.canvas.g)
                if not r2.ok:
                    continue
                p2 = H.subst(e.params, r2.env)
                ev2 = sorted({fid for c in r2.checked for fid in c["fact_ids"][:1]})
                if e.offer:
                    ctx.offer(e.kind, p2, cause=task["id"])
                else:
                    ctx.log.publish(e.kind, ctx.me, refs=[v for v in p2.values() if isinstance(v, str)], evidence=ev2, causes=[task["id"]],
                                    payload={"params": p2}, event_id=f"{task['id']}:{e.kind}", task_id=task["id"])
            save_local("idle", None)
            ctx.note("handover", "complete", task=task["id"], reason=f"evidence {ev}")
            return Command(goto=END, update={"phase": "done", "outcome": "completed", "history": [{**rec, "ok": True, "evidence": ev}]})
        if a in ("release", "fail"):
            why = str(d.get("reason") or a)[:400]
            if task["id"] in hb:
                hb.pop(task["id"]).end()
            try:
                (ctx.log.release if a == "release" else ctx.log.fail)(task["id"], ctx.me, task["token"], why, event_id=f"{task['id']}:{a}:{ctx.me}:{time.time_ns()}")
            except ctx.log.Refused as e:
                why += f" (log refused: {e})"
            save_local("idle", None)
            ctx.note("handover", a, task=task["id"], reason=why)
            return Command(goto=END, update={"phase": "idle", "task": None, "outcome": a, "history": [{**rec, "ok": True, "reason": why}]})
        return Command(goto="planner", update={"notes": [msg("handover", f"unknown protocol action {a}")]})

    # ---------------- skill layer (non-mobility skills) ----------------
    def skill(state: G1State):
        st = state["step"]
        ex = S.run(ctx, st["skill"], st["params"])
        ctx.note("skill", "exec", skill=st["skill"], params=st["params"], ok=ex["ok"], reason=ex["reason"])
        return {"exec": ex, "nav": {}, "history": [{"id": f"exec-{int(ex['t0'] * 1000)}", "agent": "skill", "skill": ex["skill"],
                                                     "params": ex["params"], "ok": ex["ok"], "reason": ex["reason"], "backend": ex["backend"]}]}

    def post_step(state: G1State):
        st, task = state.get("step") or {}, state.get("task") or {}
        obj = (st.get("params") or {}).get("object")
        tray_like = bool(obj) and bool(((M.priors(ctx.pack).get(obj) or {}).get("attrs") or {}).get("support"))
        sends = [Send("memory_audit", {**state, "audit_mode": "after_step"})]
        if tray_like and st.get("skill") in ("pick", "carry", "place"):
            sends.append(Send("tray_verifier", dict(state)))       # runs in parallel with the memory audit
        return Command(goto=sends)

    # ---------------- waiting (no model calls) ----------------
    def wait(state: G1State):
        d, task, phase = state.get("decision") or {}, state.get("task") or {}, state.get("phase") or "idle"
        secs = max(2.0, min(60.0, float(d.get("seconds") or 10)))
        t0, why = time.time(), "timeout"
        k = ctx.pack.handovers.get(task.get("kind")) if task else None
        while time.time() - t0 < secs:
            time.sleep(1.0)
            if not task:
                break
            if phase == "claimed" and time.time() > task["claimed_at"] + task["lease_s"] - limits.lease_margin_s:
                why = "lease"
                break
            ctx.refresh()
            res = M.freshness_check(ctx.mem(), k.preconditions if phase == "claimed" else
                                    [a for a in k.preconditions if a.split("(", 1)[0] in (k.freshness_s or {})],
                                    task["params"], k.freshness_s, block_g=ctx.canvas.g)
            if res.ok:
                why = "facts fresh"
                break
            req = task.get("requested")
            if req and (ctx.log.get(req["task"]) or {}).get("status") in ("completed", "failed", "rejected", "expired", "cancelled"):
                why = "requested observation finished"
                break
        ctx.note("wait", "woke", task=task.get("id"), reason=f"{why} after {time.time() - t0:.0f} s")
        if why == "lease":                              # hard rule: never sit on a claim we cannot renew
            return Command(goto="handover", update={"decision": {"action": "release", "reason": "stale: waiting for a fresh observation; "
                                                                 "released before the claim lease ends, will re-claim when memory is fresh"}})
        return Command(goto="memory_audit", update={"notes": [msg("wait", f"waited {time.time() - t0:.0f} s ({why})")]})

    g = StateGraph(G1State)
    g.add_node("memory_audit", memory_audit.build(ctx))
    g.add_node("planner", planner.build(ctx, limits))
    g.add_node("safety", safety.build(ctx, limits))
    g.add_node("navigation", navigation.build(ctx, limits))
    g.add_node("tray_verifier", tray_verifier.build(ctx, limits))
    g.add_node("handover", handover)
    g.add_node("skill", skill)
    g.add_node("post_step", post_step)
    g.add_node("wait", wait)
    g.add_edge(START, "memory_audit")
    g.add_edge("memory_audit", "planner")
    g.add_edge("tray_verifier", "planner")
    g.add_edge("navigation", "post_step")
    g.add_edge("skill", "post_step")
    return g.compile(checkpointer=checkpointer, store=store or InMemoryStore())
