"""RobotTeam: one robot = one LangGraph StateGraph(TeamState) whose agents are compiled subgraphs.

    START -> planner --Command(goto)--> safety --(veto)--> planner
                                          \--(ok; approval via interrupt())--> Send(worker that handles the skill)
                                                                              + Send(every fanout monitor)   [parallel]
             worker, monitors -> audit -> [verifier for that skill] -> planner -> ... -> END

The planner (PlannerAgent) is the supervisor and the only node that routes with Command. Between robots there is no
planner: a team only offers / claims / accepts / completes handover tasks (HandoverTools) and shares facts (Store)."""
from __future__ import annotations
import json, re, time
from typing import Any, Dict, List, Optional

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send, interrupt

from .agents import Agent, ExecutorAgent, MemoryAuditNode, MonitorAgent, SafetyNode, VerifierAgent
from .handover import HandoverTools
from .spec import AgentSpec
from .state import TeamState

import os
NAME_RE = re.compile(r"^[A-Za-z0-9_-]+$")
OFFER = "offer_handover"



def step_sig(skill, params, arm=None) -> str:
    """Step signature for failure memory and the repeat gate: skill + params, plus the arm when the step names one (multi-arm
    robots; e2ediag_7 F7-4). Without an arm it is the previous skill:params form."""
    p = json.dumps(params, sort_keys=True)
    return f"{skill}@{arm}:{p}" if arm else f"{skill}:{p}"

class PlannerAgent(Agent):
    """The robot's reasoning planner and team supervisor. Task mode: decide whether to claim an offered task, re-verify
    its preconditions (accept), then closed-loop goal planning: ONE step per call from the goal, skills, world rules,
    body, shared memory and the results so far; route the step to the agent that handles it; finish when the success
    atoms hold in memory. Duty mode (no task): duty(); default none. Override prompt()/decide_claim()/duty() per robot."""
    # No planner budget (Dhruv 2026-11-26 00:39, experiment): no step or call limit; CROSSBOT_PLANNER_BUDGET=1 restores 16/22.
    # max_fails (consecutive failed executor steps) stays as a safety stop, not a budget.
    max_exec, max_calls = (16, 22) if os.environ.get("CROSSBOT_PLANNER_BUDGET") == "1" else (None, None)
    max_fails = 3

    def planner_meta(self, where: str, task_id=None) -> dict:
        """After every planner call: report a free-text fallback in the run's fallbacks list and log CONTEXT_FULL when the
        reply stopped because the context is full (there is no other token limit)."""
        m = dict(getattr(self.ctx.planner, "last_meta", None) or {})
        fb = m.get("fallback")
        if fb:
            self.ctx.fallback(fb["id"], f"{fb['where']} <- {where}", fb["why"], task=task_id)
        rf = m.get("retry_fallback")                     # a dead connection retried once (PLANNER-TIMEOUT-RETRY, with elapsed time)
        if rf:
            self.ctx.fallback(rf["id"], f"{rf['where']} <- {where}", rf["why"], task=task_id)
        if (m.get("repetition") or {}).get("flag"):
            self.ctx.journal("planner_repetition", task=task_id, where=where, seed=m.get("seed"), **{k: m["repetition"].get(k) for k in ("max_repeats", "repeated_share", "top")})
        self.ctx.journal("planner_call", task=task_id, where=where, **{k: m.get(k) for k in ("seed", "finish_reason", "prompt_tokens", "completion_tokens",
                                                                                         "reasoning_tokens", "latency_s", "provider", "served_by",
                                                                                         "generation_id", "cost", "length_cause",
                                                                                         "attempts", "error", "idle_applied")})
        if m.get("finish_reason") == "length":
            self.ctx.journal("CONTEXT_FULL", task=task_id, where=where, prompt_tokens=m.get("prompt_tokens"),
                             completion_tokens=m.get("completion_tokens"), latency_s=m.get("latency_s"))
        return m

    def __init__(self, spec, ctx, decide_claims: bool = True):
        super().__init__(spec, ctx)
        self.ho = HandoverTools(ctx)
        self.decide_claims = decide_claims
        self.team: "RobotTeam" = None          # set by RobotTeam

    # ---------------- helpers ----------------
    def kind(self, state):
        return self.ctx.pack.handovers[state["task"]["kind"]]

    def success(self, state):
        from ....tasks import handover as H
        self.ctx.refresh()
        k = self.kind(state)
        return H.check_atoms(self.ctx.mem(), k.success, {**state["task"]["env"], "self": self.ctx.robot}, time.time(), k.freshness_s,
                             block_g=self.ctx.canvas.g)

    def team_text(self) -> str:
        rows = [f"- {a.spec.name} ({a.spec.role}{', ' + a.spec.model if a.spec.model else ''}): {a.spec.description}" for a in self.team.agents]
        return "\n".join(rows)

    def prompt(self, state, check) -> str:
        from ....runtime import task_planner as TPL
        t, k = state["task"], self.kind(state)
        g = self.ctx.mem()
        known = self.ctx.memory_ids()
        ents = sorted(e for e in known if not str(e).startswith(("chair_", "seat")))[:60]
        emb = TPL.reach_table(self.ctx.robot, self.ctx.resume, self.ctx.pack, self.ctx.canvas.g, ents)
        hist = [h for h in state.get("history") or []]
        fb = state.get("feedback") or ""
        if not check.ok and hist:
            fb += " Memory check: the goal is NOT yet verified (missing: " + "; ".join(check.missing + check.stale) + ")."
        base = TPL.build_prompt(self.ctx.robot, t["kind"], k, t["env"], TPL.skills_text(self.ctx.catalog, self.ctx.caps),
                                TPL.rules_text(self.ctx.pack), emb, TPL.facts_text(g), hist, fb.strip())
        extra = (f"\n\nYOUR TEAM (agents inside this robot; you are its planner):\n{self.team_text()}\n"
                 f"Each step you choose goes to the team's safety agent first (it can veto it), then to the agent that runs that skill.\n\n"
                 f"OTHER ROBOTS work only through handover tasks. Kinds you may offer (use the step "
                 f'{{"skill": "{OFFER}", "params": {{"kind": "<kind>", "<param>": "<entity id>"}}}}):\n'
                 f"{self.ho.kinds_text(exclude=[t['kind']])}\n"
                 f"Offer a handover when your task description asks you to involve another robot (do it when it says), or when work "
                 f"outside your own goal must follow for someone (then do it after your own goal holds and return an empty plan).\n"
                 f'To wait for another robot (e.g. until a partner has claimed your request and arrived), use the step '
                 f'{{"skill": "wait", "params": {{"seconds": 5-30}}}}.')
        from . import decisions
        extra += decisions.PROMPT_HELP
        recs = list(state.get("step_records") or [])[-3:]
        if recs:
            extra += ("\n\nOUTCOMES OF YOUR RECENT STEPS (action_failed = the robot reported failure; contradicted = a fresh observation "
                      "shows something else; unverified = nothing observed shows the effect, so look at the affected entity before "
                      "repeating a step that changes the world):\n" + "\n".join("- " + self.outcome_line(r) for r in recs))
        return base + extra

    def decide_claim(self, state) -> (bool, str):
        if not self.decide_claims or self.ctx.planner is None:
            return True, "eligible (claim decision by capability only)"
        t = state["task"]; k = self.ctx.pack.handovers[t["kind"]]
        others = [x for x in self.ctx.log.tasks(statuses=["claimed", "accepted", "in_progress"]) if x.get("claimed_by") == self.ctx.robot]
        p = (f"You are the planner of robot '{self.ctx.robot}' ({getattr(self.ctx.resume, 'embodiment_class', '')}). Another party offered a task.\n"
             f"TASK {t['kind']}: {k.description}\nParameters: {json.dumps(t['env'])}\nDone when: {'; '.join(k.success)}\n"
             f"Needs skills: {list(k.required_skills)}. Your skills: {self.ctx.caps}. Hint, robot types usually suited: {list(k.prefer or [])}.\n"
             f"Your current tasks: {[x['task_id'] for x in others] or 'none'}.\n"
             f'Should YOU claim it now? Answer ONLY JSON: {{"claim": true|false, "why": "<one sentence>"}}')
        out, txt, dt = self.ctx.planner.ask_json(p, key="claim")
        self.planner_meta("claim", t["task_id"])
        self.ctx.journal("claim_decision", task=t["task_id"], claim=None if out is None else out.get("claim"), reason=(out or {}).get("why"),
                         latency_s=round(dt, 1), raw=None if out else txt[-300:])
        if out is None:
            return True, "claim decision unparsable; defaulting to eligible"
        return bool(out.get("claim")), str(out.get("why"))[:300]

    def loop_guard(self, state):
        """Issue F4 loop guard: repeated actions without progress are shown to the planner (and journalled) so it replans;
        4 identical executions in a row end the task as failed. Returns (repeats, message) or None."""
        ex = [h for h in state.get("history") or [] if h.get("executed")]
        if not ex:
            return None
        sig = lambda h: (h.get("skill"), json.dumps(h.get("params"), sort_keys=True), str(h.get("arm")))
        n = 1
        while n < len(ex) and sig(ex[-1 - n]) == sig(ex[-1]):
            n += 1
        failed = {}
        for h in ex:
            if not h.get("ok"):
                failed[sig(h)] = failed.get(sig(h), 0) + 1
        rep = [f"{s[0]}({s[1]}) failed {c} times (last reason: {next((h.get('why') for h in reversed(ex) if sig(h) == s), '')})"
               for s, c in failed.items() if c >= 2]
        if n < 2 and not rep:
            return None
        msg = "LOOP GUARD: "
        if n >= 2:
            last = ex[-1]
            msg += (f"you ran {last.get('skill')}({json.dumps(last.get('params'))}) {n} times in a row "
                    f"({'it succeeded but did not move you closer to the goal' if last.get('ok') else 'it failed: ' + str(last.get('why'))}). ")
        if rep:
            msg += "Repeated failures: " + "; ".join(rep) + ". "
        msg += "Do NOT repeat these; choose a different action that removes the reason they fail."
        self.ctx.journal("loop_guard", task=(state.get("task") or {}).get("task_id"), repeats=n, reason=msg[:500])
        return n, msg

    def route_for(self, skill: str) -> Optional[str]:
        return self.team.handler_for(skill)

    # ---------------- duty (no task) ----------------
    duty_every_s: Optional[float] = None       # the process runs a duty thread this often (None: never)

    def duty_step(self, state) -> Optional[Dict[str, Any]]:
        """The ONE standing step to take now ({skill, params, why}) or None to stay idle. Default (team mode, issue F2): the
        robot's own planner decides from memory (fact ages: stale or missing observations, unseen arrivals, door events) and
        open requests from other robots, and the reason is journalled. Override per robot."""
        if self.ctx.planner is None:
            return None
        from ....runtime import task_planner as TPL
        now = time.time()
        facts = sorted((f for f in self.ctx.canvas.g.facts.values() if f.valid_to is None), key=lambda f: -f.valid_from)[:90]
        frows = "\n".join(f"{f.predicate}({f.subject}, {f.obj})  age {now - f.valid_from:.0f} s, by {f.observer or '?'}" for f in facts)
        open_t = [t for t in self.ctx.log.tasks(statuses=["offered", "claimed", "accepted", "in_progress"])]
        trows = "\n".join(f"- {(t.get('payload') or {}).get('kind')} {json.dumps((t.get('payload') or {}).get('params'))}: {t.get('status')}"
                          f" (by {t.get('claimed_by') or '-'}, offered by {t.get('created_by')})" for t in open_t[:20]) or "none"
        last = (state.get("scratch") or {}).get("last_duty")
        p = (f"You are the planner of robot '{self.ctx.robot}' ({getattr(self.ctx.resume, 'embodiment_class', '')}). You have no task right now.\n"
             f"Decide whether to do ONE standing action now to keep the shared memory useful for the team (for example to refresh "
             f"observations that are stale or missing, or to check something other robots will need), or to stay idle.\n\n"
             f"YOUR SKILLS:\n{TPL.skills_text(self.ctx.catalog, self.ctx.caps)}\n\n"
             f"PLACES (regions you can name): {sorted(self.ctx.canvas.g.regions)[:40]}\n\n"
             f"SHARED MEMORY (current facts, newest first, with age):\n{frows}\n\nOPEN HANDOVER TASKS:\n{trows}\n\n"
             f'Answer ONLY JSON: {{"skill": "<one of your skills or null>", "params": {{...}}, "why": "<one sentence citing the memory that makes it worth doing now>"}}')
        out, txt, dt = self.ctx.planner.ask_json(p, key="skill")
        self.planner_meta("duty")
        step = None
        if out and out.get("skill"):
            step = {"skill": out.get("skill"), "params": dict(out.get("params") or {}), "why": str(out.get("why"))[:300]}
            bad = TPL.validate_step(step, self.ctx.catalog, self.ctx.caps, self.ctx.memory_ids())
            if bad:
                self.ctx.journal("duty_decision", skill=step["skill"], params=step["params"], reason=step["why"], rejected=bad, latency_s=round(dt, 1))
                return None
        self.ctx.journal("duty_decision", skill=(step or {}).get("skill"), params=(step or {}).get("params"), reason=(out or {}).get("why"),
                         latency_s=round(dt, 1), raw=None if out else txt[-300:])
        return step

    def duty(self, state):
        hist = state.get("history") or []
        if hist:
            h = hist[-1]
            if h.get("executed") and h.get("handed_back"):   # ended early so the planner can decide (F6-6): no failure memory,
                outs_ = self.ctx.extra.setdefault("duty_outcomes", {})       # no calibration; the planner sees it as HANDED BACK
                k_ = f"{h.get('skill')}:{json.dumps(h.get('params'), sort_keys=True)}"
                outs_[k_] = {"ok": False, "handed_back": True, "why": str(h.get("handed_back"))[:240], "t": time.time(),
                             "skill": h.get("skill"), "params": h.get("params")}
                self.ctx.journal("duty_handed_back", skill=h.get("skill"), params=h.get("params"), why=h.get("handed_back"))
            elif h.get("executed"):                      # duty outcome: failure memory (repeat gate) + calibration of the prediction
                from . import predict
                res = state.get("result") or {}
                ok = bool(res.get("success")) if "success" in res else bool(h.get("ok"))
                pred = state.get("prediction") or {}
                rec = {"skill": h.get("skill"), "params": h.get("params"), "class": "verified" if ok else "action_failed",
                       "evidence": str(res.get("failure_reason") or h.get("why") or "")[:200], "affected": [], "t": time.time(),
                       "pose": predict.robot_pose(self.ctx.mem(), self.ctx.robot)}
                self.remember_failure(rec, ok)
                self.ctx.extra.setdefault("duty_outcomes", {})[f"{h.get('skill')}:{json.dumps(h.get('params'), sort_keys=True)}"] = {
                    "ok": ok, "why": rec["evidence"], "t": rec["t"], "skill": h.get("skill"), "params": h.get("params")}
                cal = predict.calibration_record(self.ctx, pred.get("decision_id"), pred.get("p_success"), pred.get("predicted_atoms"), ok,
                                                 rec["class"], None, h.get("skill"), h.get("params"))
                if cal:
                    self.ctx.journal("prediction_calibration", **cal)
            else:                                      # returned before execution (prediction check / safety): the duty planner
                # sees it on its next decision (e2ediag_3a: navigate_to was returned 9 times and the planner never saw why)
                outs_ = self.ctx.extra.setdefault("duty_outcomes", {})
                k_ = f"{h.get('skill')}:{json.dumps(h.get('params'), sort_keys=True)}"
                prev_ = outs_.get(k_) or {}
                outs_[k_] = {"ok": False, "returned": True, "why": str(h.get("why") or "")[:240], "t": time.time(), "skill": h.get("skill"),
                             "params": h.get("params"), "returns": int(prev_.get("returns") or 0) + 1,
                             "last_executed": prev_.get("last_executed") or ({k: prev_.get(k) for k in ("ok", "why", "t")} if prev_ and not prev_.get("returned") else None)}
            return Command(goto=END, update={"phase": "idle", "outcome": {"status": "duty_done", "ok": bool(h.get("ok")), "step": h},
                                             "route": [self.visit("duty step done")]})
        step = self.duty_step(state)
        agent = self.route_for((step or {}).get("skill"))
        if not step or agent is None:
            return Command(goto=END, update={"phase": "idle", "outcome": {"status": "idle"}, "route": [self.visit("idle")]})
        step = {**step, "agent": agent}
        # same order as task steps: the planner chose ONE step -> prediction check -> safety -> execute
        return Command(goto=self.team.CHECK, update={"step": step, "route": [self.visit(f"duty step {step['skill']} -> check -> {agent}")]})

    # ---------------- the supervisor node ----------------
    def node(self, state: TeamState):
        if state.get("mode") == "duty":
            return self.duty(state)
        phase = state.get("phase") or "intake"
        if phase == "intake":
            return self.intake(state)
        if phase in ("accepted", "running"):
            t = state.get("task") or {}
            if t.get("token"):
                lost = self.ho.still_mine(t, t["token"])
                if lost:                                  # lease lost (expired / taken): stop; the task is re-offered and this
                    self.ho.stop_lease(t, why=lost)       # process re-claims it through the normal intake path on its next tick
                    self.ctx.journal("claim_lost", task=t.get("task_id"), reason=lost, phase=phase)
                    return Command(goto=END, update={"phase": "lost", "outcome": {"status": "claim_lost", "reason": lost},
                                                     "route": [self.visit("claim lost: " + lost + "; ending this thread, re-claim via intake")]})
                self.ho.keep_lease(t)                     # idempotent: (re)starts the renewal timer, e.g. after a process restart
            return self.decide_running(state)
        return Command(goto=END, update={"route": [self.visit(f"end ({phase})")]})

    def decide_running(self, state):
        if True:
            outc = self.outcome_check(state)              # step 5: re-observed memory vs the last step's prediction
            if not outc:
                return self.plan_step(state)
            rec = outc[0]
            note = " Last step outcome: " + self.outcome_line(rec)
            done_pred = {**(state.get("prediction") or {}), "compared": True}
            cmd = self.plan_step({**state, "prediction": done_pred, "step_records": list(state.get("step_records") or []) + outc,
                                  "feedback": ((state.get("feedback") or "") + note).strip()})
            upd = dict(getattr(cmd, "update", None) or {})
            upd.setdefault("prediction", done_pred)
            upd["predictions"] = list(upd.get("predictions") or []) + outc
            upd["step_records"] = list(upd.get("step_records") or []) + outc
            return Command(goto=cmd.goto, update=upd)

    def reobserve_for_accept(self, task):
        """Optional callable(task) for check_preconditions: re-measure through this team's own perception once when an
        accept-time check (e.g. the order's cup) fails. None (default): no re-observation; teams override (xArm: inspect)."""
        return None

    def _entity_state(self, ents):
        """Current world facts about these entities as a comparable set (predicate, subject, object, value); timestamps and
        confidence are left out, so a re-observation that only refreshes the same facts is not a change."""
        g = self.ctx.mem()
        out = set()
        for f in list(getattr(g, "facts", {}).values()):
            if f.valid_to is None and getattr(f, "scope", "world") == "world" and (f.subject in ents or (isinstance(f.obj, str) and f.obj in ents)):
                ob = f.obj if isinstance(f.obj, (str, int, bool)) or f.obj is None else (round(f.obj, 2) if isinstance(f.obj, float) else json.dumps(f.obj, sort_keys=True, default=str))
                out.add((f.predicate, f.subject, str(ob)))
        return out

    def _release_backoff(self, t):
        """e2ediag_8 F8-3: a task released because its preconditions were not verified (e.g. 'mug_1 not empty, fill 0.831') was
        re-claimed and re-observed every ~3.4 s (283 times; the repeat guard and max_fails live inside one claim). It is not
        re-claimed while every current fact about the entities its release named is unchanged; any change (a new fact, a
        closed one, another value) lets it be claimed again. CROSSBOT_RELEASE_BACKOFF=0 restores immediate re-claims."""
        if os.environ.get("CROSSBOT_RELEASE_BACKOFF", "1") == "0":
            return None
        memo = (self.ctx.extra.get("release_memo") or {}).get(t.get("task_id"))
        if not memo:
            return None
        if self._entity_state(memo["ents"]) != memo["state"]:
            self.ctx.extra["release_memo"].pop(t.get("task_id"), None)
            return None
        n = memo["skipped"] = int(memo.get("skipped", 0)) + 1
        if n == 1 or n % 50 == 0:
            self.ctx.journal("release_backoff", task=t.get("task_id"), skipped=n, released_at=memo["t"], ents=sorted(memo["ents"]),
                             reason=memo["why"][:200])
        return (f"released at {memo['t']:.0f} ({memo['why'][:160]}); nothing about {', '.join(sorted(memo['ents'])) or 'its entities'} "
                f"has changed since, so it is not claimed again yet")

    def _remember_release(self, t, why, texts):
        g = self.ctx.mem()
        known = set(getattr(g, "entities", {})) | set(getattr(g, "regions", {}) or {})
        ents = {w for txt in texts for w in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", str(txt)) if w in known and w != self.ctx.robot}
        if not ents:
            return
        self.ctx.extra.setdefault("release_memo", {})[t.get("task_id")] = {"t": time.time(), "why": why, "ents": ents,
                                                                           "state": self._entity_state(ents), "skipped": 0}

    def intake(self, state):
        t = state["task"]
        held = self._release_backoff(t)
        if held:
            return Command(goto=END, update={"phase": "declined", "outcome": {"status": "declined", "reason": held},
                                             "route": [self.visit("declined: " + held)]})
        ok, why = self.decide_claim(state)
        if not ok:
            return Command(goto=END, update={"phase": "declined", "outcome": {"status": "declined", "reason": why},
                                             "route": [self.visit("declined: " + why)]})
        token = self.ho.claim(t)
        if not token:
            return Command(goto=END, update={"phase": "lost", "outcome": {"status": "claim_refused", "reason": "another robot holds it or it closed"},
                                             "route": [self.visit("claim refused")]})
        t = {**t, "token": token}
        res = self.ho.check_preconditions(t, reobserve=self.reobserve_for_accept(t))
        if not res.ok:
            why = "preconditions not verified in fresh memory: " + "; ".join(res.missing + res.stale)
            offers = []
            k = self.ctx.pack.handovers[t["kind"]]
            for os_ in getattr(k, "on_stale", None) or []:          # pack-declared evidence requests (data, not code)
                from ....tasks import handover as H
                params = H.subst(dict(os_.params), {**t["env"], **(res.env or {})})
                try:
                    offers.append(self.ho.offer(os_.kind, params, cause=t["task_id"], vouched=(t["payload"].get("refs") or [])))
                except Exception as e:
                    self.ctx.journal("offer_error", task=t["task_id"], reason=f"{type(e).__name__}: {e}"[:300])
            rel = self.ho.release(t, token, why)
            self._remember_release(t, why, list(res.missing) + list(res.stale))
            return Command(goto=END, update={"task": t, "phase": "released", "outcome": {"status": "released", "reason": why},
                                             "handovers": [rel] + offers, "route": [self.visit("released: " + why)]})
        env = {**t["env"], **{k_: v for k_, v in (res.env or {}).items() if not str(k_).startswith("_")}}
        acc = self.ho.accept(t, token, env)
        t = {**t, "env": env, "status": "accepted"}
        return Command(goto=self.spec.name, update={"task": t, "phase": "running", "handovers": [{"op": "claim", "task": t["task_id"]}, acc],
                                                    "route": [self.visit("claimed + accepted: " + why)]})

    def fail(self, state, why):
        t = state["task"]
        rec = self.ho.fail(t, t["token"], why)
        recs = [rec] + self.publish_delivery_outcome(t, "failed")
        return Command(goto=END, update={"phase": "failed", "outcome": {"status": "failed", "reason": why}, "handovers": recs,
                                         "route": [self.visit("failed: " + why)]})

    def publish_delivery_outcome(self, t, status) -> List[Dict[str, Any]]:
        """Shared record of how a delivery to a person ended (order admission reads it; core/order_admission.py). Not a served fact."""
        try:
            from .order_admission import delivery_outcome, DELIVERY_OUTCOME
            p = delivery_outcome(self.ctx, t, status)
            if not p:
                return []
            return [self.ho.publish(DELIVERY_OUTCOME, p, refs=[x for x in (p.get("person"), p.get("table")) if x],
                                    causes=[p["order"]] if p.get("order") else [], task_id=t.get("task_id"))]
        except Exception as e:
            self.ctx.journal("delivery_outcome_error", task=t.get("task_id"), error=f"{type(e).__name__}: {str(e)[:200]}")
            return []

    def follow_ons(self, state, check) -> List[Dict[str, Any]]:
        """Team mode (issue F1): after its goal holds, the planner itself decides whether work must follow for whoever
        the task serves and offers it (handover kinds from the pack; no pack emits). Override per robot."""
        if self.ctx.planner is None:
            return []
        from ....runtime import task_planner as TPL
        t, k = state["task"], self.kind(state)
        p = (f"You are the planner of robot '{self.ctx.robot}'. Your task {t['kind']} ({k.description}) with parameters {json.dumps(t['env'])} "
             f"is now done: its goal ({'; '.join(k.success)}) holds in memory.\n\nCURRENT SHARED MEMORY (facts):\n{TPL.facts_text(self.ctx.mem())}\n\n"
             f"HANDOVER KINDS other robots can take:\n{self.ho.kinds_text(exclude=[t['kind']])}\n\nYOUR SKILLS: {self.ctx.caps}\n\n"
             f"Is the purpose behind your task fully achieved for the person or party it serves, or does more work have to happen that "
             f"you cannot do with your own body? If more work is needed, offer it as handover task(s) with entity ids from memory.\n"
             f'Answer ONLY JSON: {{"why": "<reasoning>", "offers": [{{"kind": "<kind>", "params": {{"<param>": "<entity id>"}}}}]}}')
        out, txt, dt = self.ctx.planner.ask_json(p, key="offers")
        self.planner_meta("follow_ons", t["task_id"])
        self.ctx.journal("follow_on_decision", task=t["task_id"], reason=(out or {}).get("why"), offers=(out or {}).get("offers"),
                         latency_s=round(dt, 1), raw=None if out else txt[-300:])
        recs = []
        for o in (out or {}).get("offers") or []:
            if not isinstance(o, dict) or o.get("kind") not in self.ctx.pack.handovers or o.get("kind") == t["kind"]:
                continue
            try:
                recs.append(self.ho.offer(o["kind"], dict(o.get("params") or {}), cause=t["task_id"], vouched=(t["payload"].get("refs") or []),
                                          via="planner_follow_on"))
            except Exception as e:
                self.ctx.journal("offer_error", task=t["task_id"], kind=o.get("kind"), reason=f"{type(e).__name__}: {e}"[:300])
        return recs

    def finish(self, state, check):
        from ....tasks import handover as H
        t, k = state["task"], self.kind(state)
        ev = sorted({fid for c in check.checked for fid in c.get("fact_ids", [])[:1]})
        recs = [self.ho.complete(t, t["token"], {"env": t["env"], "steps": len([h for h in state.get("history") or [] if h.get("executed")])}, ev)]
        try:                         # served memory: only after a sensor-verified delivery to the person's table (core/served.py)
            from .served import record_if_delivered
            sv = record_if_delivered(self.ctx, state)
            if sv:
                recs.append({"op": "served", **sv})
        except Exception as e_:
            self.ctx.journal("served_record_error", task=t.get("task_id"), error=f"{type(e_).__name__}: {str(e_)[:200]}")
        recs += self.publish_delivery_outcome(t, "completed")
        offered = {h.get("kind") for h in state.get("handovers") or [] if h.get("op") == "offer"}
        if not self.ctx.baseline:
            recs += self.follow_ons(state, check)
            offered |= {r.get("kind") for r in recs if r.get("op") == "offer"}
            for e in getattr(k, "emits", None) or []:            # diagnostic only: what the pack WOULD have offered
                if e.offer and e.kind not in offered and H.check_atoms(self.ctx.mem(), e.when, t["env"], time.time(), block_g=self.ctx.canvas.g).ok:
                    self.ctx.journal("follow_on_not_offered", task=t["task_id"], kind_not_offered=e.kind,
                                     reason="pack emits would offer it; team mode leaves it to the planner (not offered)")
            return Command(goto=END, update={"phase": "completed", "outcome": {"status": "completed", "evidence": ev}, "handovers": recs,
                                             "route": [self.visit("goal verified; completed; follow-ons decided by planner")]})
        for e in getattr(k, "emits", None) or []:                 # BASELINE flag: pack-declared follow-ons (labelled F1)
            if e.offer and e.kind in offered:
                continue
            r = H.check_atoms(self.ctx.mem(), e.when, t["env"], time.time(), block_g=self.ctx.canvas.g)
            if not r.ok:
                continue
            params = H.subst(e.params, r.env)
            evs = sorted({fid for c in r.checked for fid in c["fact_ids"][:1]})
            try:
                self.ctx.fallback("F1", "PlannerAgent.finish (baseline flag)", f"pack emits {'offered' if e.offer else 'published'} {e.kind}",
                                  task=t["task_id"])
                if e.offer:
                    rec = self.ho.offer(e.kind, params, cause=t["task_id"], evidence=evs, vouched=(t["payload"].get("refs") or []),
                                        via="pack_emits_fallback")
                else:
                    rec = self.ho.publish(e.kind, {"params": params}, refs=[v for v in params.values() if isinstance(v, str)], evidence=evs,
                                          causes=[t["task_id"]], task_id=t["task_id"])
                recs.append(rec)
            except Exception as ex:
                self.ctx.journal("emit_error", task=t["task_id"], kind=e.kind, reason=f"{type(ex).__name__}: {ex}"[:300])
        return Command(goto=END, update={"phase": "completed", "outcome": {"status": "completed", "evidence": ev}, "handovers": recs,
                                         "route": [self.visit("goal verified; completed")]})

    def outcome_check(self, state) -> List[Dict[str, Any]]:
        """Step 5 (re-observe and compare) with the recovery classification (Dhruv 2026-11-26 03:41). The last executed step's
        prediction is compared with memory after execution + audit and classified: action_failed (the executor said so),
        contradicted (a fresh observation says otherwise), unverified (no fresh observation shows the effect: not observed or not
        observable from the views used) or verified. One short record per step {skill, expected, observed, class, evidence} goes
        to the journal, the team Store (non-verified) and the next prompt."""
        pred = state.get("prediction") or {}
        hist = state.get("history") or []
        last = hist[-1] if hist else {}
        if not pred or not last.get("executed") or pred.get("compared"):
            return []
        from . import predict
        res = state.get("result") or {}
        ok = bool(res.get("success")) if "success" in res else bool(last.get("ok"))
        since = float(pred.get("t") or 0.0)
        if last.get("handed_back"):       # ended early so the planner can decide (F6-6): not an outcome of the prediction, not a failure
            rec = {"task": (state.get("task") or {}).get("task_id"), "skill": pred.get("skill"), "params": pred.get("params"), "arm": pred.get("arm"),
                   "class": "handed_back", "expected": [], "missing": [], "affected": [], "observed": [], "evidence": str(last["handed_back"])[:240],
                   "step_t0": since, "t": time.time(), "pose": predict.robot_pose(self.ctx.mem(), self.ctx.robot),
                   "p_success": pred.get("p_success"), "predictor": pred.get("predictor")}
            self.ctx.journal("step_outcome", **rec)
            from . import decisions
            decisions.update(self.ctx, pred.get("decision_id"), status="handed_back", outcome={"class": "handed_back", "evidence": rec["evidence"], "t": rec["t"]})
            return [rec]
        c = predict.classify(pred, ok, res, self.ctx.mem(), since)
        rec = {"task": (state.get("task") or {}).get("task_id"), "skill": pred.get("skill"), "params": pred.get("params"), "arm": pred.get("arm"),
               "class": c["class"], "expected": c["expected"], "missing": c["missing"], "affected": c["affected"], "observed": c["observed"],
               "evidence": c["evidence"], "step_t0": since, "t": time.time(), "pose": predict.robot_pose(self.ctx.mem(), self.ctx.robot),
               "p_success": pred.get("p_success"), "predictor": pred.get("predictor")}
        self.ctx.journal("step_outcome", **rec)
        exp = list(c["expected"] or [])
        cal = predict.calibration_record(self.ctx, pred.get("decision_id"), pred.get("p_success"), exp, ok, c["class"],
                                         (len(exp) - len(c["missing"])) / len(exp) if exp else None, pred.get("skill"), pred.get("params"))
        if cal:
            self.ctx.journal("prediction_calibration", **cal)
        self.remember_failure(rec, ok)
        from . import decisions
        rec["decision_id"] = pred.get("decision_id")
        decisions.update(self.ctx, pred.get("decision_id"), status="executed",
                         outcome={"class": c["class"], "evidence": c["evidence"], "observed": c["observed"], "missing": c["missing"],
                                  "affected": c["affected"], "t": rec["t"]})
        if c["class"] != "verified" and getattr(self.ctx, "store", None) is not None:
            try:
                self.ctx.store.put(("robot", self.ctx.robot, "prediction_outcomes"), f"{rec['task']}:{int(rec['t'] * 1000)}", rec)
            except Exception as ex:
                self.ctx.journal("prediction_outcome_store_error", error=str(ex)[:200])
        return [rec]

    def remember_failure(self, rec: Dict[str, Any], ok: bool) -> None:
        """Per-robot memory of the last failed / unverified outcome per step signature (skill, arm, params), read by the repeat gate.
        The task it failed in is kept: a task step's failure gates repeats within that task only; a duty step's (no task) gates
        every later identical step of the robot (e2ediag_7 F7-4)."""
        sig = step_sig(rec.get("skill"), rec.get("params"), rec.get("arm"))
        memo = self.ctx.extra.setdefault("fail_memo", {})
        if ok and rec.get("class") in (None, "verified"):
            memo.pop(sig, None); return
        memo[sig] = {"t": float(rec.get("t") or time.time()), "class": rec.get("class") or "action_failed", "evidence": rec.get("evidence"),
                     "affected": list(rec.get("affected") or []), "pose": rec.get("pose"), "task": rec.get("task"), "arm": rec.get("arm")}

    @staticmethod
    def outcome_line(r: Dict[str, Any]) -> str:
        step = f"{r.get('skill')}({json.dumps(r.get('params'), sort_keys=True)})"
        line = f"{step}: {str(r.get('class')).upper()} - {r.get('evidence')}"
        if r.get("class") in ("unverified", "contradicted") and r.get("affected"):
            line += f". Before repeating {r.get('skill')}, observe {', '.join(r['affected'])}."
        return line

    def plan_step(self, state):
        hist = state.get("history") or []
        calls = int(state.get("planner_calls") or 0)
        if (self.max_exec is not None and sum(1 for h in hist if h.get("executed")) >= self.max_exec) or \
                (self.max_calls is not None and calls >= self.max_calls):
            return self.fail(state, f"limit reached ({len(hist)} steps, {calls} planner calls) without the goal")
        if int(state.get("fails_in_row") or 0) >= self.max_fails:
            last = hist[-1] if hist else {}
            return self.fail(state, f"{self.max_fails} failed steps in a row; last {last.get('skill')}{last.get('params')}: {last.get('why')}")
        guard = self.loop_guard(state)
        if guard and guard[0] >= 4:
            return self.fail(state, "no progress (loop guard): " + guard[1])
        check = self.success(state)
        if guard:
            state = {**state, "feedback": ((state.get("feedback") or "") + " " + guard[1]).strip()}
        prompt = self.prompt(state, check)
        try:
            out, txt, dt = self.ctx.planner.ask_json(prompt, key="plan")
        except Exception as e:
            self.planner_meta("plan_step", state["task"]["task_id"])      # journals the failed call and any retry fallback
            return self.fail(state, f"planner unreachable: {type(e).__name__}: {str(e)[:200]}")
        calls += 1
        meta = self.planner_meta("plan_step", state["task"]["task_id"])
        pdir = self.ctx.state_dir / self.ctx.robot / "planner_calls"
        pdir.mkdir(parents=True, exist_ok=True)
        head = {k: meta.get(k) for k in ("seed", "finish_reason", "prompt_tokens", "completion_tokens", "reasoning_tokens", "latency_s",
                                         "first_token_s", "structured", "thinking", "sampling", "max_tokens", "timeout_s", "reasoning_chars",
                                         "content_chars", "repetition", "fallback", "provider", "served_by", "generation_id", "cost", "idle_applied",
                                         "length_cause")}
        (pdir / f"{state['task']['task_id']}_{calls:02d}.txt").write_text(prompt + "\n\n===== META =====\n" + json.dumps(head, default=str)
                                                                         + "\n\n===== REPLY =====\n" + txt, encoding="utf-8")
        if meta.get("finish_reason") == "length":
            return Command(goto=self.spec.name, update={"planner_calls": calls, "feedback": "Your previous answer did not fit in the context. Answer more briefly.",
                                                        "route": [self.visit("CONTEXT_FULL", latency_s=round(dt, 1))]})
        if out is None:
            return Command(goto=self.spec.name, update={"planner_calls": calls, "feedback": "Your last answer had no parsable JSON with a 'plan' key. Answer with ONLY the JSON.",
                                                        "route": [self.visit("unparsable reply", latency_s=round(dt, 1))]})
        plan = [p for p in out.get("plan") or [] if isinstance(p, dict)]
        self.ctx.journal("plan", task=state["task"]["task_id"], call=calls, model=self.ctx.planner.model, latency_s=round(dt, 1),
                         reasoning=str(out.get("reasoning"))[:800], plan=plan, goal_holds=out.get("goal_holds"), verified=check.ok)
        upd = {"planner_calls": calls, "plan": plan, "reasoning": str(out.get("reasoning"))[:800], "feedback": ""}
        if out.get("recall"):                       # the planner chose to read shared decision memory before deciding (read-only)
            from . import decisions
            n_rec = int((state.get("scratch") or {}).get("recalls_in_row") or 0) + 1
            if n_rec > 3:
                why = "you asked for decision memory 3 times in a row without choosing a step; decide a step from what you have"
                return Command(goto=self.spec.name, update={**upd, "feedback": why, "fails_in_row": int(state.get("fails_in_row") or 0) + 1,
                                                            "scratch": {"recalls_in_row": n_rec}, "route": [self.visit("recall refused: " + why)]})
            r = decisions.recall(self.ctx, out.get("recall"))
            return Command(goto=self.spec.name, update={**upd, "feedback": decisions.recall_text(r), "scratch": {"recalls_in_row": n_rec},
                                                        "route": [self.visit(f"recall {json.dumps(out.get('recall'), default=str)[:120]} -> "
                                                                             f"{[x['id'] for x in r['results']]}", latency_s=round(dt, 1))]})
        upd["scratch"] = {"recalls_in_row": 0}
        if not plan:
            if check.ok:
                return self.finish({**state, **upd}, check)
            return Command(goto=self.spec.name, update={**upd, "feedback": "You returned an empty plan but the goal is not verified in memory.",
                                                        "route": [self.visit("empty plan but goal not verified", latency_s=round(dt, 1))]})
        step = dict(plan[0])
        from . import decisions
        drec = decisions.record(self.ctx, state, step, str(out.get("reasoning") or ""), calls)
        decisions.put(self.ctx, drec)
        step["decision_id"] = drec["id"]
        if step.get("skill") == OFFER:
            return self.offer_step(state, step, upd, dt)
        if step.get("skill") == "wait":           # waiting for another robot is a decision, not a failure (bounded 5-30 s)
            try:
                secs = min(30.0, max(5.0, float((step.get("params") or {}).get("seconds") or 10)))
            except Exception:
                secs = 10.0
            time.sleep(secs)
            h = {"skill": "wait", "params": {"seconds": secs}, "ok": True, "executed": False, "why": f"waited {secs:.0f} s: {step.get('why') or ''}"[:200]}
            return Command(goto=self.spec.name, update={**upd, "history": [h], "fails_in_row": 0,
                                                        "route": [self.visit(f"wait {secs:.0f} s ({str(step.get('why') or '')[:120]})", latency_s=round(dt, 1))]})
        agent = self.route_for(step.get("skill"))
        if agent is None:
            h = {"skill": step.get("skill"), "params": step.get("params"), "ok": False, "executed": False,
                 "why": f"REJECTED: no agent in this team runs skill {step.get('skill')!r}; your skills are {self.ctx.caps}"}
            return Command(goto=self.spec.name, update={**upd, "history": [h], "route": [self.visit(h["why"])]})
        step["agent"] = agent
        return Command(goto=self.team.CHECK, update={**upd, "step": step,
                       "route": [self.visit(f"step {step.get('skill')}{json.dumps(step.get('params'))} -> {agent}", latency_s=round(dt, 1))]})

    def offer_step(self, state, step, upd, dt):
        params = dict(step.get("params") or {})
        kind = params.pop("kind", None)
        t = state["task"]
        if kind not in self.ctx.pack.handovers:
            h = {"skill": OFFER, "params": step.get("params"), "ok": False, "executed": False, "why": f"REJECTED: unknown handover kind {kind!r}"}
            return Command(goto=self.spec.name, update={**upd, "history": [h], "route": [self.visit(h["why"])]})
        try:
            rec = self.ho.offer(kind, params, cause=t["task_id"], vouched=(t["payload"].get("refs") or []), via="planner")
            h = {"skill": OFFER, "params": {"kind": kind, **params}, "ok": True, "executed": False, "why": None}
            return Command(goto=self.spec.name, update={**upd, "history": [h], "handovers": [rec],
                                                        "route": [self.visit(f"offered {kind} {json.dumps(params)}", latency_s=round(dt, 1))]})
        except Exception as e:
            h = {"skill": OFFER, "params": {"kind": kind, **params}, "ok": False, "executed": False, "why": f"offer refused: {type(e).__name__}: {str(e)[:200]}"}
            return Command(goto=self.spec.name, update={**upd, "history": [h], "route": [self.visit(h["why"])]})


class RobotTeam:
    CHECK = "prediction_check"           # core node: checks the planner's CHOSEN step against memory + declared rules
    """Builder. agents: every non-planner agent (exactly one SafetyNode and one MemoryAuditNode; at least one executor or
    worker; any number of monitors (fanout) and verifiers). Agent names must match [A-Za-z0-9_-]+ and be unique."""

    def __init__(self, ctx, planner: PlannerAgent, agents: List[Agent], approval_policy=None):
        self.ctx, self.planner, self.agents = ctx, planner, list(agents)
        planner.team = self
        names = [planner.name] + [a.name for a in self.agents]
        bad = [n for n in names if not NAME_RE.match(n)]
        if self.CHECK in names:
            raise ValueError(f"agent name {self.CHECK!r} is reserved for the core prediction check node")
        if bad or len(set(names)) != len(names):
            raise ValueError(f"agent names must be unique [A-Za-z0-9_-]+: {names}")
        self.safety = self._one(SafetyNode, "safety")
        self.audit = self._one(MemoryAuditNode, "audit")
        self.workers = [a for a in self.agents if a.spec.role in ("executor", "worker")]
        if not self.workers:
            raise ValueError("a team needs at least one executor/worker agent")
        self.monitors = [a for a in self.agents if a.spec.fanout]
        self.verifiers = [a for a in self.agents if a.spec.role == "verifier"]
        from . import predict, zero_rule
        pname = getattr(ctx, "predictor", None) or zero_rule.predictor_name()
        self.predictor = predict.make_predictor(pname)
        try:
            ctx.journal("team_mode_flags", mode=ctx.mode, predictor=self.predictor.name,
                        pack_emits=zero_rule.pack_emits_enabled(ctx.mode), pack_duties=zero_rule.pack_duties_enabled(ctx.mode),
                        seat_association=zero_rule.seat_association_enabled(ctx.mode))
        except Exception:
            pass

    def _one(self, cls, role):
        xs = [a for a in self.agents if isinstance(a, cls)]
        if len(xs) != 1:
            raise ValueError(f"a team needs exactly one {role} agent ({cls.__name__}); got {[a.name for a in xs]}")
        return xs[0]

    @property
    def all_agents(self) -> List[Agent]:
        return [self.planner] + self.agents

    def describe(self) -> List[Dict[str, Any]]:
        return [{"name": a.spec.name, "role": a.spec.role, "model": a.spec.model, "tools": a.spec.tools, "handles": a.spec.handles,
                 "fanout": a.spec.fanout, "after": a.spec.after, "description": a.spec.description} for a in self.all_agents]

    def handler_for(self, skill: Optional[str]) -> Optional[str]:
        if skill not in self.ctx.caps:
            return None
        for a in self.workers:                       # a specific handler wins over a catch-all executor
            if skill in a.spec.handles:
                return a.name
        for a in self.workers:
            if "*" in a.spec.handles or not a.spec.handles:
                return a.name
        return None

    # ---------------- graph ----------------
    def _wrap(self, agent: Agent):
        sub = agent.build()

        def node(state: TeamState, _sub=sub):
            out = _sub.invoke({"inp": dict(state)})
            return out.get("out") or {}
        return node

    def _safety_node(self):
        sub = self.safety.build()

        def node(state: TeamState):
            upd = sub.invoke({"inp": dict(state)}).get("out") or {}
            v = upd.get("verdict") or {}
            if v.get("ok") and v.get("approval"):
                decision = interrupt({"robot": self.ctx.robot, "task": (state.get("task") or {}).get("task_id"), "step": state.get("step"),
                                      "reason": v["approval"]})
                approved = bool((decision or {}).get("approved"))
                self.ctx.journal("approval", step=state.get("step"), reason=v["approval"], decision=decision)
                v = {**v, "approved": approved, "approved_by": (decision or {}).get("by")}
                upd["verdict"] = v
                if not approved:
                    v["ok"] = False
                    upd["history"] = [{"skill": state["step"].get("skill"), "params": state["step"].get("params"), "ok": False, "executed": False,
                                       "why": "NOT APPROVED: " + str((decision or {}).get("why") or v["approval"])}]
                    upd["feedback"] = "The operator did not approve your last step: " + str((decision or {}).get("why") or v["approval"])
            return upd
        return node

    def _check_node(self):
        """Step 3 of observe -> decide -> CHECK -> execute -> compare. Never ranks or picks: pass, or a reason for the planner."""
        from . import predict

        def node(state: TeamState):
            step = dict(state.get("step") or {})
            t0 = time.time()
            gate = self._repeat_gate(state, step)
            from . import decisions
            if gate:
                decisions.update(self.ctx, step.get("decision_id"), status="returned_by_check", check_reasons=[gate])
                self.ctx.journal("repeat_without_observation", step=step, reason=gate)
                h = {"skill": step.get("skill"), "params": step.get("params"), "arm": step.get("arm"), "ok": False, "executed": False,
                     "why": "PREDICTION CHECK: " + gate}
                return {"prediction": {}, "history": [h], "fails_in_row": int(state.get("fails_in_row") or 0) + 1,
                        "route": [{"agent": self.CHECK, "role": "prediction", "t": time.time(), "note": ("returned to planner: " + gate)[:300]}],
                        "feedback": "The prediction check returned your step: " + gate}
            try:
                r = self.predictor.check(self.ctx, step, state)
            except Exception as ex:
                self.ctx.fallback("PREDICT-ERROR", "RobotTeam.prediction_check", f"{type(ex).__name__}: {str(ex)[:200]}", step=step.get("skill"))
                r = {"ok": True, "reasons": [], "prediction": None, "error": str(ex)[:200]}
            if r.get("unavailable"):
                self.ctx.fallback("PREDICT-UNAVAILABLE", "RobotTeam.prediction_check", "; ".join(r.get("reasons") or [])[:300],
                                  step=step.get("skill"), decision_id=step.get("decision_id"))
            self.ctx.journal("prediction_check", step=step, ok=r["ok"], reasons=r["reasons"], prediction=r.get("prediction"),
                             predictor=self.predictor.name, p_success=r.get("p_success"), predicted_atoms=r.get("predicted_atoms"),
                             failure_risk=r.get("failure_risk"), decision_id=step.get("decision_id"), latency_s=round(time.time() - t0, 3))
            visit = {"agent": self.CHECK, "role": "prediction", "t": time.time(),
                     "note": ("pass" if r["ok"] else "returned to planner: " + "; ".join(r["reasons"]))[:300]}
            if r["ok"]:
                decisions.update(self.ctx, step.get("decision_id"),
                                 predicted={"atoms": (r.get("prediction") or {}).get("predicted_atoms"), "p_success": r.get("p_success"),
                                            "failure_risk": r.get("failure_risk"), "predictor": self.predictor.name, "at": t0, "kind": "expectation"})
                return {"prediction": {**(r.get("prediction") or {}), "compared": False, "t": t0, "decision_id": step.get("decision_id")},
                        "route": [visit]}
            decisions.update(self.ctx, step.get("decision_id"), status="returned_by_check", check_reasons=list(r["reasons"]))
            h = {"skill": step.get("skill"), "params": step.get("params"), "arm": step.get("arm"), "ok": False, "executed": False,
                 "why": "PREDICTION CHECK: " + "; ".join(r["reasons"])}
            return {"prediction": {}, "history": [h], "route": [visit],
                    "feedback": "The prediction check returned your step: " + "; ".join(r["reasons"])}
        return node

    def _repeat_gate(self, state, step) -> Optional[str]:
        """Recovery policy (Dhruv 2026-11-27 20:18): ANY step (side-effecting or not, e.g. survey) identical (skill + params) to one
        that just failed, or whose last outcome was unverified/contradicted, is returned while nothing relevant changed since:
        no fresh fact about the entities it concerns or about this robot, and no change of the robot's own pose estimate
        (moved >= 0.3 m or sigma changed >= 0.1 m). Failures of duty steps are remembered per robot (ctx.extra['fail_memo']).
        Counts toward max_fails. Never picks the next step."""
        from . import predict
        # e2ediag_7 F7-4: the signature includes the arm (a multi-arm station retrying with its other arm is a different step), and a
        # remembered failure from ANOTHER task does not gate this task's steps (fail_memo spanned orders: one TrackingError on the
        # left arm returned the right-arm retry and every later order's first look, 27 returns, 10 orders stalled)
        sig = step_sig(step.get("skill"), step.get("params"), step.get("arm"))
        cur_task = (state.get("task") or {}).get("task_id")
        last = None
        recs = list(state.get("step_records") or [])
        if recs:
            r0 = recs[-1]
            if step_sig(r0.get("skill"), r0.get("params"), r0.get("arm")) == sig and r0.get("class") not in ("verified", "handed_back"):
                last = {"t": float(r0.get("t") or 0.0), "class": r0.get("class"), "evidence": r0.get("evidence"),
                        "affected": list(r0.get("affected") or []) if r0.get("class") in ("unverified", "contradicted") else [],
                        "pose": r0.get("pose")}
        memo = (self.ctx.extra.get("fail_memo") or {}).get(sig)
        if memo and memo.get("task") and memo.get("task") != cur_task:
            memo = None                          # failed in another task: its own task's guard handled it
        if memo and (last is None or float(memo.get("t") or 0) > last["t"]):
            last = dict(memo)
        if last is None:
            return None
        g = self.ctx.mem()
        known = set(getattr(g, "entities", {})) | set(getattr(g, "regions", {}) or {})
        ents = list(last.get("affected") or []) or predict._entities_in(dict(step.get("params") or {}), known)
        since = float(last.get("t") or 0.0)
        fresh = [x for x in predict.fresh_facts(g, ents, since)]
        # own pose refreshes and its own continuous person sightings (sees_person, refreshed every poll) are not news about the step
        fresh += [x for x in predict.fresh_facts(g, [self.ctx.robot], since) if not x.startswith(("at_position(", "near(", "sees_person("))]
        if fresh:
            return None
        ev = str(last.get("evidence") or "")
        if any(k in ev for k in ("SAM 3", "Cosmos", "unavailable", "timed out", "no answer")) and time.time() - since > 120.0:
            return None                          # failed on an external service, not on the world: one retry after 2 min
        now_pose, then_pose = predict.robot_pose(g, self.ctx.robot), last.get("pose")
        if now_pose and then_pose:
            moved = ((now_pose[0] - then_pose[0]) ** 2 + (now_pose[1] - then_pose[1]) ** 2) ** 0.5
            if moved >= 0.3 or abs(now_pose[2] - then_pose[2]) >= 0.1:
                return None
        what = ", ".join(ents) if ents else "the place it concerns"
        arm_txt = f" with the {step.get('arm')} arm" if step.get("arm") else ""
        return (f"you would repeat {step.get('skill')}({json.dumps(step.get('params'), sort_keys=True)}){arm_txt} whose last outcome was "
                f"{last.get('class')} ({str(last.get('evidence'))[:200]}), and since then nothing new about {what} or this robot has been "
                f"observed and its own position estimate has not changed (pose/sigma). Change what made it fail first (for example "
                f"re-localise or observe {what}), then decide.")

    def _after_check(self, state: TeamState):
        return self.safety.name if state.get("prediction") else self.planner.name     # {} = returned to the planner

    def _after_safety(self, state: TeamState):
        v = state.get("verdict") or {}
        if not v.get("ok"):
            return self.planner.name
        target = (state.get("step") or {}).get("agent")
        sends = [Send(target, dict(state))]
        sends += [Send(m.name, dict(state)) for m in self.monitors if m.name != target]
        return sends

    def _after_audit(self, state: TeamState):
        skill = (state.get("step") or {}).get("skill")
        for v in self.verifiers:
            if skill in v.spec.after:
                return v.name
        return self.planner.name

    def build(self) -> StateGraph:
        g = StateGraph(TeamState)
        g.add_node(self.planner.name, self.planner.node, destinations=tuple([self.CHECK, self.planner.name, END]))
        g.add_node(self.CHECK, self._check_node())
        g.add_conditional_edges(self.CHECK, self._after_check, [self.safety.name, self.planner.name])
        g.add_node(self.safety.name, self._safety_node())
        for a in self.agents:
            if a is self.safety:
                continue
            g.add_node(a.name, self._wrap(a))
        g.add_edge(START, self.planner.name)
        g.add_conditional_edges(self.safety.name, self._after_safety, [self.planner.name] + [w.name for w in self.workers] + [m.name for m in self.monitors])
        for a in self.workers + [m for m in self.monitors if m not in self.workers]:
            g.add_edge(a.name, self.audit.name)
        g.add_conditional_edges(self.audit.name, self._after_audit, [self.planner.name] + [v.name for v in self.verifiers])
        for v in self.verifiers:
            g.add_edge(v.name, self.planner.name)
        return g

    def compile(self, checkpointer=None, store=None):
        return self.build().compile(checkpointer=checkpointer, store=store, name=f"team_{self.ctx.robot}")
