"""Planner agent (G1): the robot's one reasoning model (Qwen3.5-35B on the DGX Spark, thinking off) and the team's
supervisor (core PlannerAgent: claim decision, accept, one step per call from goal + skills + rules + memory, Command
routing to Safety and the workers, completion with evidence, follow-on events).

G1 additions:
  * claim: never claims its own requests (e.g. the locate_person it offered for another robot).
  * stale preconditions are REFRESHED, not failed: when a precondition is present but older than its freshness bound
    (e.g. the guest's table seen 225 s ago with a 60 s bound), the team keeps the claim (phase "refreshing") and the
    model chooses how to get a fresh observation: observe itself (survey / inspect / walk there), request it from the
    other robots through the handover log (a kind whose goal re-observes that fact), or wait for one already requested.
    It accepts as soon as the preconditions are fresh, and releases the claim before its lease runs out otherwise
    (a claim cannot be renewed before accept), so another robot or a later attempt can take it.
  * the planning prompt adds the G1 body, memory WITH AGES and the freshness bounds the Safety agent enforces."""
from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Dict

from langgraph.graph import END
from langgraph.types import Command

from crossbot.agents.team.core import PlannerAgent, last_json
from crossbot.tasks import handover as H

from crossbot.core.world import parse_atom
from . import memory as M
from .memory_audit import refresh_options
from . import topview as TV
from .rules import OBSERVATION_SKILLS, live_skills, demo_table, on_stale_kinds

TERMINAL = ("completed", "failed", "cancelled", "expired", "rejected")


class G1Planner(PlannerAgent):
    max_refresh_calls = 6

    def __init__(self, spec, ctx, limits):
        super().__init__(spec, ctx)
        self.limits = limits

    # ---------------- prompt for goal planning (running phase) ----------------
    def body_text(self) -> str:
        """Facts about this body only (limits, sensors, what each walk ends at); no advice on which step to take."""
        r, L = self.ctx.resume, self.limits
        return (f"{self.ctx.robot}: {r.identity.name}; mobile {r.embodiment_class}, walks at up to {L.max_base_speed_mps} m/s; two dexterous "
                f"hands, bimanual payload {r.manipulation.bimanual_payload_kg} kg; human stop distance {L.human_stop_distance_m} m; a tray needs both "
                f"hands; tray tilt limit {L.tray_tilt_max_deg} deg. Sensors: head D435, MID-360 lidar, and {TV.SENSOR}. pick, place and inspect "
                f"of X need the memory fact near({self.ctx.robot}, X). look_around(angle_deg) turns in place by 1..90 deg (+ left; angle_deg is a "
                f"required number, there is no 360 deg scan) and refreshes the top view without walking; advance(bearing_deg, distance_m) turns to a bearing of the view (+ left) and walks 0.05..1.0 m "
                f"straight on live clearance; both run only unloaded and only on a frame the body itself checks; approach(table, side) ends "
                f"at a stance in front of that side of a table in the view, facing it; navigate_to ends at a map approach pose (tray pickup); "
                f"carry is the loaded walk." + ("" if live_skills() is None else f" Skills your body runs in this run: {list(live_skills())}."))

    # ---------------- the top-camera observation a decision is made on (planner and refresh prompts) ----------------
    def cite_view(self, state):
        view = TV.read(self.ctx)
        cobs, ckind, why_not = TV.choose_cited(view, self.limits.perceived_max_age_s, self.limits.latest_max_age_s)
        # the exact observation + frame this decision is made on: the prediction check (Cosmos) and Safety use THIS one, never
        # another image and never a newer view (coordinator 02:44); missing / stale / mismatched / rotated out -> step refused
        cf = TV.cite(cobs) if cobs is not None else None
        # V9-1: the decision's PEOPLE come from the newest frame with usable people (capture <= perceived_max_age_s), cited
        # beside the geometry frame; S19 compares live people against these
        pobs, pwhy = TV.newest_people(view, self.limits)
        if cf:
            cf["kind"] = ckind
            cf["people_obs"] = pobs
            cf["people_frame_id"] = (pobs or {}).get("frame_id")
            cf["people_age_s"] = TV.people_age_s(pobs)
            cf["people_why_none"] = pwhy
        self.ctx.extra["g1_cited_frame"] = cf
        self.ctx.journal("top_view_in_prompt", cited={k: v for k, v in (cf or {}).items() if k not in ("obs", "people_obs")} or None, cited_kind=ckind,
                         not_usable=why_not, task=(state.get("task") or {}).get("task_id"), via=view.get("via"),
                         latest_age_s=TV.age_s(view.get("view")), perceived_age_s=TV.age_s(view.get("perceived")))
        return view, cf, ckind, why_not

    def cite_text(self, cf, ckind, why_not) -> str:
        if cf and ckind == "stored":
            # v14_r1: the stored frame is complete decision context; the producer's withheld/stale wording of the newest files was
            # read by the planner as "my view is stale" and it chose a refresh turn instead of a step (facts only, no advice)
            a = TV.age_s(cf.get("obs"))
            return (f'TOP-CAMERA FRAME FOR THIS DECISION: {cf["frame_id"]} (stored by the body at capture'
                    + (f", {a:.1f} s old" if a is not None else "") + '; free space, people and tables as measured at capture). '
                    f'Add "frame_id": "{cf["frame_id"]}" to your step. The prediction check and Safety judge look_around, advance and '
                    f'approach on exactly this frame; it is valid decision context while it is at most {self.limits.cited_max_age_s:.0f} s '
                    f'old. Before moving, the body itself checks a live frame (at most 0.5 s old) and refuses if anything got worse.')
        if cf:
            return (f'TOP-CAMERA FRAME FOR THIS DECISION: {cf["frame_id"]} ({ckind} frame' + (f"; {why_not}" if why_not else "")
                    + f'). Add "frame_id": "{cf["frame_id"]}" to your step. The prediction check and Safety judge look_around, advance and '
                    f'approach on exactly this frame; it must still exist and be at most {self.limits.cited_max_age_s:.0f} s old when they check.')
        return ("TOP-CAMERA FRAME FOR THIS DECISION: none usable (" + str(why_not) + "); look_around, advance and approach are refused "
                "without one.")

    def live_menu(self, text: str) -> str:
        """T13-3 (coordinator v13r2Hold): the plan_step skill menu lists only the skills the live body runs (CROSSBOT_G1_LIVE_SKILLS).
        It is the tool list, not a choice: Safety S10 still vetoes any other skill. Unchanged when no live list is set."""
        live = live_skills()
        if live is None:
            return text
        from crossbot.runtime import task_planner as TPL
        menu = [s for s in self.ctx.caps if s in live]
        full = TPL.skills_text(self.ctx.catalog, self.ctx.caps)
        if full and full in text:
            self.ctx.journal("skill_menu", listed=menu, not_listed=[s for s in self.ctx.caps if s not in live])
            return text.replace(full, TPL.skills_text(self.ctx.catalog, menu), 1)
        self.ctx.journal("skill_menu", listed=None, why="skills text not found in the core prompt; menu unfiltered (S10 still vetoes)")
        return text

    def prompt(self, state, check) -> str:
        base = self.live_menu(super().prompt(state, check))
        k = self.kind(state)
        rows = "\n".join(M.fact_rows(self.ctx.canvas.g, time.time()))
        view, cf, ckind, why_not = self.cite_view(state)
        if demo_table():
            fresh = f"DESTINATION: this run delivers to the configured table {demo_table()} (a demo fixture, not a customer observation)."
        else:
            fresh = (f"FRESHNESS: this task trusts these facts only within (s): {json.dumps(k.freshness_s or {})}. The safety agent vetoes carrying "
                     f"or placing at a destination chosen by a fact older than that.")
        cite_txt = "\n\n" + self.cite_text(cf, ckind, why_not)
        expect = ('EXPECT: give each step an "expect" list of the memory atoms you predict it makes true, in the fact form above, '
                  'e.g. {"skill": "pick", "params": {...}, "expect": ["held_by(tray, ' + self.ctx.robot + ')"]}. The prediction check tests '
                  'your chosen step against memory and the top-camera frame before safety; after execution you see where re-observed '
                  'memory differs from your prediction.')
        return (base + f"\n\nYOUR BODY IN WORDS: {self.body_text()}\n\nWHAT YOUR TOP CAMERA AND LIDAR MEASURE NOW:\n"
                + TV.text(view, self.limits.cited_max_age_s, obs=(cf or {}).get("obs"), people_obs=(cf or {}).get("people_obs")) + f"\n\nSHARED MEMORY WITH AGE AND OBSERVER (same facts as above):\n{rows}\n\n"
                + fresh + "\n\n" + expect + cite_txt)

    # ---------------- terminal body refusals: no replanning can change them in this run ----------------
    # G1-L1 (crossbot/robots/g1/cafe_controller.py): loaded motion is not certified, so the body refuses carry and place at
    # admission and keeps the picked tray held in place. Retrying, waiting or choosing another step cannot lift it; the task
    # fails at once with the body's reason (the tray stays held; there is no release or lowering skill).
    TERMINAL_REFUSALS = ("G1-L1",)

    def terminal_refusal(self, state):
        """2fa607e: an executed step the body refused with G1-L1 is terminal. Since the top-camera team layer, Safety S14 vetoes
        the same loaded motion BEFORE the body (fail-closed on loaded_motion); that veto is terminal too, so the composition keeps
        2fa607e's behaviour (task failed at once, no further model call) whichever of the two refuses first."""
        for h in reversed(state.get("history") or []):
            why = str(h.get("why") or "")
            if not h.get("ok") and any(m in why for m in self.TERMINAL_REFUSALS) and (h.get("executed") or "S14 G1-L1" in why):
                return why
        return None

    # ---------------- loop guard (F4): repeated no-progress is shown to the model and journalled ----------------
    def plan_step(self, state):
        term = self.terminal_refusal(state)
        if term:
            self.ctx.journal("terminal_refusal", task=(state.get("task") or {}).get("task_id"), reason=term[:300])
            return self.fail(state, "terminal body refusal, not retried: " + term)
        hist = state.get("history") or []
        tail = hist[-3:]
        if len(tail) == 3 and not any(h.get("ok") for h in tail):
            note = ("LOOP GUARD: your last 3 steps made no progress: " +
                    "; ".join(f"{h.get('skill')}{json.dumps(h.get('params'))} -> {str(h.get('why'))[:120]}" for h in tail) + ".")
            self.ctx.journal("loop_guard", task=(state.get("task") or {}).get("task_id"), reason=note[:600])
            state = {**state, "feedback": ((state.get("feedback") or "") + " " + note).strip()}
        rem = self.remedies(state) if self.ctx.baseline else ""     # team mode: veto reasons only (facts), no remedy text
        if rem:
            state = {**state, "feedback": ((state.get("feedback") or "") + " " + rem).strip()}
        return super().plan_step(state)

    def remedies(self, state) -> str:
        """Turn the safety rules that vetoed the last step(s) into the action that resolves them, so the next planner call
        chooses the remedy instead of retrying a vetoed action. The remedies restate what each rule allows (world rules),
        not a task recipe; the kind to ask for comes from the env pack (on_stale)."""
        hist = (state.get("history") or [])[int((state.get("scratch") or {}).get("resumed_at_hist") or 0):]   # only since the last refresh
        tail = []
        for h in reversed(hist):
            if h.get("executed"):
                break
            tail.append(str(h.get("why") or ""))
        ids = sorted({m for w in tail for m in re.findall(r"\bS(?:5|6|8|9|10|11|12)\b", w)}, key=lambda s: int(s[1:]))
        if not ids:
            return ""
        k = self.kind(state)
        ask = ", ".join(on_stale_kinds(k)) or "a handover kind whose goal re-observes that fact"
        R = {"S5": "S5: navigate_to the object/target named in the veto itself before pick/place.",
             "S6": f"S6: the fact that chose the destination is stale. Do not move or place; refresh it: offer_handover kind {ask} "
                   f"(the robot that perceives it answers) and wait for the fresh fact, or observe it yourself only with a skill your body runs.",
             "S8": "S8: only place is allowed now.",
             "S9": "S9: you are already there; do the next manipulation (place / pick) directly, do not walk again.",
             "S10": f"S10: your body cannot run that skill; for a fresh observation offer_handover kind {ask}.",
             "S11": "S11: you hold the tray; the only way to move is carry(object, dest=<table>).",
             "S12": "S12: walks must end at a map approach pose; use the object or table the veto names."}
        bc = self._bounded_check(state.get("task") or {}) if (state.get("task") or {}).get("token") else None
        if bc is not None and bc.ok:                        # the stale fact has been refreshed: those remedies no longer apply
            fresh = "; ".join(f"{a}" for a in (getattr(bc, "fresh", None) or [])) or "the task's freshness-bounded facts"
            for i in ("S6", "S10"):
                if i in R:
                    R[i] = (f"{i}: no longer applies, {fresh} is FRESH now; do not offer another handover or observe again, "
                            f"continue with the step it blocked (carry / place).")
        text = "REMEDIES for the vetoes since your last executed step (" + str(len(tail)) + " vetoed): " + " ".join(R[i] for i in ids)
        self.ctx.journal("remedy", task=(state.get("task") or {}).get("task_id"), rules=ids, vetoed=len(tail))
        return text

    # ---------------- redundant handover requests ----------------
    def offer_step(self, state, step, upd, dt):
        """Refuse an offer that cannot help: a refresh kind (the pack's on_stale for this task) while the task-bound facts
        are fresh, or the same kind+params while an earlier offer of it is still open (f10_lab_1125c re-offered
        locate_person 9 times after the answer arrived)."""
        params = dict(step.get("params") or {})
        kind = params.get("kind")
        t = state.get("task") or {}
        k = self.kind(state)
        why = None
        nl = self.live_kind_refusal(kind, offering=True) if kind else None
        if nl:
            why = f"REJECTED: {nl}"
        if why is None and kind and kind in on_stale_kinds(k):
            bc = self._bounded_check(t) if t.get("token") else None
            if bc is not None and bc.ok:
                why = f"REJECTED: {kind} refreshes facts that are fresh now ({'; '.join(getattr(bc, 'fresh', None) or []) or 'task-bound facts'})"
        if why is None and kind:
            same = [x for x in self.ctx.log.tasks(statuses=["offered", "claimed", "accepted", "in_progress"])
                    if (x.get("payload") or {}).get("kind") == kind and x.get("created_by") == self.ctx.robot
                    and all(((x.get("payload") or {}).get("params") or {}).get(p) == v for p, v in params.items() if p != "kind")]
            if same:
                why = f"REJECTED: {kind} {json.dumps({p: v for p, v in params.items() if p != 'kind'})} is already requested ({same[0].get('task_id')}, still open)"
        if why:
            self.ctx.journal("offer_refused", task=t.get("task_id"), kind=kind, reason=why)
            h = {"skill": step.get("skill"), "params": step.get("params"), "ok": False, "executed": False, "why": why}
            return Command(goto=self.spec.name, update={**upd, "history": [h], "route": [self.visit(why)]})
        return super().offer_step(state, step, upd, dt)

    # ---------------- one-coffee demo: configured customer table ----------------
    def demo_intake(self, state, t, why):
        """Accept with the destination bound to the configured demo table. Every precondition that does not choose the
        destination (cup on the tray, coffee in it, tray not held) must still hold in memory, as written by the robot that
        prepared the tray (xArm measurements); only the guest-location atoms are replaced by the fixture, and that is
        reported as fallback DEMO-TABLE."""
        from types import SimpleNamespace
        k = self.ctx.pack.handovers[t["kind"]]
        table = demo_table()
        fresh_preds = set((k.freshness_s or {}).keys())
        keep, dropped, var = [], [], None
        for a in k.preconditions or []:
            neg, pr, s, o = parse_atom(a)
            if not neg and pr in fresh_preds:
                dropped.append(a)
                if str(o).startswith("?"):
                    var = str(o)[1:]
            else:
                keep.append(a)
        params = {**((t.get("payload") or {}).get("params") or {}), **(t.get("env") or {})}
        res = M.freshness_check(self.ctx.mem(), keep, params, {}, block_g=self.ctx.canvas.g)
        if not res.ok:
            why2 = "preconditions not in memory: " + "; ".join(list(res.missing) + list(res.stale))
            rel = self.ho.release(t, t["token"], why2)
            return Command(goto=END, update={"task": t, "phase": "released", "outcome": {"status": "released", "reason": why2},
                                             "handovers": [rel], "route": [self.visit("released: " + why2)]})
        self.ctx.fallback("DEMO-TABLE", "G1Planner.demo_intake",
                          f"destination bound to the configured demo table {table} (CROSSBOT_G1_DEMO_TABLE); preconditions not checked: {dropped}",
                          task=t["task_id"])
        env = {**(res.env or {}), **({var: table} if var else {}), "_demo_table": table}
        return self.accept(state, t, SimpleNamespace(ok=True, env=env, stale=[], missing=[]),
                           f"claimed + accepted (demo: destination = configured table {table}, labelled DEMO-TABLE): " + why)

    # ---------------- completion only after physical verification ----------------
    def finish(self, state, check):
        """Complete only when the Tray verifier passed the place step: tray on the target, released, and resting supported by
        the table with the hands off (executor contact forces). Memory saying on(tray, table) is not enough on its own."""
        tray = (state.get("scratch") or {}).get("tray") or {}
        crit = {c.get("check"): c.get("result") for c in tray.get("checks") or []}
        need = ("on_target", "released", "stable")
        missing = [c for c in need if crit.get(c) != "pass"]
        if tray.get("skill") != "place" or tray.get("verdict") == "fail" or missing:
            why = ("goal facts hold in memory but the delivery is not physically verified: last tray verdict "
                   f"{tray.get('skill')}/{tray.get('verdict')}, checks not passed {missing}")
            self.ctx.journal("completion_withheld", task=(state.get("task") or {}).get("task_id"), reason=why)
            fails = int((state.get("scratch") or {}).get("withheld") or 0) + 1
            if fails >= 3:
                return self.fail(state, why)
            return Command(goto=self.spec.name, update={"feedback": why, "scratch": {"withheld": fails}, "route": [self.visit(why[:290])]})
        return super().finish(state, check)

    # ---------------- claim ----------------
    def live_kind_refusal(self, kind: str, offering: bool = False):
        """None, or why this G1 must not claim (offering=False) or offer (offering=True) a handover kind in this run. Active only
        when the run declares the G1's live skills (CROSSBOT_G1_LIVE_SKILLS; the cafe sets navigate_to, pick, carry, place, top
        camera off). Decided in code before any model call; the claim prompt's resume skill list is not what this body runs.
        Claim is refused when the kind needs
          (a) a top-camera step (look_around / advance / approach) that is not live, or
          (b) any skill that is not live, and the kind names suited body classes that do not include this robot's class
              (e2ediag_6 F6-4: the G1 claimed serve_coffee, press/pick/place for a fixed manipulator, about 35 times and held
              the orders away from the xArm while order admission released each claim).
        Offer is refused only for (a) when the kind prefers exactly this robot's class (stand_at_guest_table). Kinds for this
        class (deliver_tray, meet_at_guest), kinds with every skill live, runs without a live list and top-camera runs with
        those steps live are unchanged."""
        live = live_skills()
        k = self.ctx.pack.handovers.get(kind)
        if live is None or k is None:
            return None
        need = list(k.required_skills or [])
        cam = [s for s in need if s in TV.CAMERA_STEPS and s not in live]
        cls = getattr(self.ctx.resume, "embodiment_class", None)
        prefer = list(k.prefer or [])
        if offering:
            if cam and cls and prefer == [cls]:
                return (f"{kind} asks for a {cls} body (this robot's class) and needs the top-camera steps {cam}, which this G1 does "
                        f"not execute in this run (live skills {list(live)})")
            return None
        if cam:
            return f"{kind} needs the top-camera steps {cam}, which this G1 does not execute in this run (live skills {list(live)})"
        other = [s for s in need if s not in live]
        if other and prefer and cls not in prefer:
            return (f"{kind} is for {prefer} bodies and needs {other}, which this G1 ({cls}) does not execute in this run "
                    f"(live skills {list(live)})")
        return None

    def decide_claim(self, state):
        rec = self.ctx.log.get(state["task"]["task_id"]) or {}
        if rec.get("created_by") == self.ctx.robot:
            return False, "my own request for another robot"
        why = self.live_kind_refusal(state["task"]["kind"])
        if why:                                       # decided before any model call: no paid claim call for a task this body cannot run
            self.ctx.journal("claim_refused_not_live", task=state["task"]["task_id"], kind=state["task"]["kind"], reason=why)
            return False, why
        return super().decide_claim(state)

    def node(self, state):
        t = state.get("task") or {}
        if t.get("token") and state.get("phase") in ("accepted", "running", "refreshing"):
            if self._keep_alive(state, t) == "exhausted":
                hist = state.get("history") or []
                vetoed = sum(1 for h in hist if not h.get("executed"))
                why = (f"planning budget exhausted: {self._progress(state, t):.0f} s without an executed step "
                       f"(limit {self.PLAN_BUDGET_S:.0f} s; {int(state.get('planner_calls') or 0)} planner calls, {vetoed} vetoed steps so far)")
                self.ctx.journal("planning_budget_exhausted", task=t["task_id"], reason=why)
                rel = self.ho.release(t, t["token"], why)
                return Command(goto=END, update={"phase": "released", "outcome": {"status": "released", "reason": why}, "handovers": [rel],
                                                 "route": [self.visit("released: " + why)]})
        if state.get("phase") == "refreshing":
            return self.refresh(state)
        if state.get("phase") in ("accepted", "running") and t.get("token"):
            bc = self._bounded_check(t)
            if bc is not None and bc.stale and not bc.missing:          # a task-bound fact went stale mid-task (e.g. during a pick)
                return Command(goto=self.spec.name, update={
                    "phase": "refreshing",
                    "scratch": {"refresh": {"mode": "running", "prev_phase": state.get("phase"), "stale": list(bc.stale),
                                            "since": time.time(), "calls": 0}},
                    "route": [self.visit("task-bound fact went STALE mid-task, refreshing before the next step: " + "; ".join(bc.stale))]})
        return super().node(state)

    KEEPALIVE_S = 60.0
    # Longest the team may plan without executing a step (unless a handover answer is awaited in time). Follows core 4c20ffe:
    # no planner budget by default (thinking-on planner calls have no timeout); CROSSBOT_PLANNER_BUDGET=1 restores 150 s.
    PLAN_BUDGET_S = 150.0 if os.environ.get("CROSSBOT_PLANNER_BUDGET") == "1" else None

    def _progress(self, state, t):
        """Seconds since the team last made progress: accept, or the last step that actually executed (vetoed steps do not count)."""
        prog = getattr(self, "_prog", None)
        if prog is None:
            prog = self._prog = {}
        n = sum(1 for h in state.get("history") or [] if h.get("executed"))
        p = prog.setdefault(t["task_id"], {"n": n, "t": float(t.get("claimed_at") or time.time())})
        if n > p["n"]:
            p.update(n=n, t=time.time())
        return time.time() - p["t"]

    def _awaiting_answer(self, state, t) -> bool:
        """A handover request for a stale fact is open and still within the refresh budget."""
        sc = (state.get("scratch") or {}).get("refresh") or {}
        if sc.get("mode") != "running" or not sc.get("request"):
            return False
        k = self.kind(state)
        return time.time() < float(sc.get("since") or 0) + float(k.lease_s) - self.limits.lease_margin_s

    def _keep_alive(self, state, t):
        """Renew the claim lease ONLY while the team is making progress: within PLAN_BUDGET_S of accept or of the last executed
        step, or while a handover answer is awaited within its deadline (body calls renew it themselves in skills.py).
        Returns "exhausted" when the planning budget ran out: the caller releases the task, so a stuck planner cannot hold
        a claim forever (f10_lab_1125b planned 142 s on vetoed steps)."""
        if state.get("phase") == "refreshing" and ((state.get("scratch") or {}).get("refresh") or {}).get("mode") != "running":
            return None                                   # before accept the lease cannot be renewed
        idle = self._progress(state, t)
        if self.PLAN_BUDGET_S is not None and idle > self.PLAN_BUDGET_S and not self._awaiting_answer(state, t):
            return "exhausted"
        hb = getattr(self, "_hb", None)
        if hb is None:
            hb = self._hb = {}
        last = hb.get(t["task_id"], float(t.get("claimed_at") or time.time()))
        if time.time() - last < self.KEEPALIVE_S:
            return None
        hb[t["task_id"]] = time.time()
        try:
            self.ho.progress(t, t["token"], {"note": "planner keep-alive", "phase": state.get("phase"), "idle_s": round(idle, 1)},
                             f"ka{int(time.time())}")
            self.ctx.journal("keep_alive", task=t["task_id"], phase=state.get("phase"), idle_s=round(idle, 1))
        except Exception as e:
            self.ctx.journal("keep_alive_error", task=t["task_id"], reason=f"{type(e).__name__}: {str(e)[:200]}")
        return None

    def _bounded_check(self, t):
        """Freshness of the task's freshness-bounded preconditions only (the others legitimately change once work starts)."""
        k = self.ctx.pack.handovers.get(t.get("kind")) if t.get("kind") else None
        if k is None or not k.freshness_s or demo_table():     # demo: the destination is a configured fixture, nothing to refresh
            return None
        atoms = [a for a in (k.preconditions or []) if parse_atom(a)[1] in k.freshness_s and not parse_atom(a)[0]]
        if not atoms:
            return None
        params = {**((t.get("payload") or {}).get("params") or {}), **(t.get("env") or {})}
        return M.freshness_check(self.ctx.mem(), atoms, params, k.freshness_s, block_g=self.ctx.canvas.g)

    def intake(self, state):
        t = state["task"]
        ok, why = self.decide_claim(state)
        if not ok:
            return Command(goto=END, update={"phase": "declined", "outcome": {"status": "declined", "reason": why}, "route": [self.visit("declined: " + why)]})
        token = self.ho.claim(t)
        if not token:
            return Command(goto=END, update={"phase": "lost", "outcome": {"status": "claim_refused", "reason": "another robot holds it or it closed"},
                                             "route": [self.visit("claim refused")]})
        t = {**t, "token": token, "claimed_at": time.time()}
        if demo_table():
            return self.demo_intake(state, t, why)
        res = self.ho.check_preconditions(t)
        if res.ok:
            return self.accept(state, t, res, "claimed + accepted: " + why)
        if res.stale and not res.missing:
            return Command(goto=self.spec.name, update={"task": t, "phase": "refreshing", "handovers": [{"op": "claim", "task": t["task_id"]}],
                                                        "scratch": {"refresh": {"stale": list(res.stale), "since": time.time(), "calls": 0}},
                                                        "route": [self.visit("claimed; preconditions present but STALE, refreshing: " + "; ".join(res.stale))]})
        why2 = "preconditions not in memory: " + "; ".join(res.missing + res.stale)
        rel = self.ho.release(t, token, why2)
        return Command(goto=END, update={"task": t, "phase": "released", "outcome": {"status": "released", "reason": why2}, "handovers": [rel],
                                         "route": [self.visit("released: " + why2)]})

    def accept(self, state, t, res, note):
        env = {**t["env"], **{k_: v for k_, v in (res.env or {}).items() if not str(k_).startswith("_")}}
        acc = self.ho.accept(t, t["token"], env)
        t = {**t, "env": env, "status": "accepted", "accepted_at": time.time()}
        return Command(goto=self.spec.name, update={"task": t, "phase": "running", "handovers": [acc], "route": [self.visit(note + f"; env {env}")]})

    # ---------------- refreshing stale preconditions ----------------
    def _poll(self, t, until, req=None) -> str:
        while time.time() < until:
            time.sleep(1.0)
            if self.ho.check_preconditions(t).ok:
                return "fresh"
            if req and (self.ctx.log.get(req) or {}).get("status") in TERMINAL:
                return "request finished"
        return "timeout"

    def refresh(self, state):
        t, k = state["task"], self.kind(state)
        sc = dict((state.get("scratch") or {}).get("refresh") or {})
        running = sc.get("mode") == "running"
        res = self._bounded_check(t) if running else self.ho.check_preconditions(t)
        if running and (res is None or res.ok or res.missing):
            note = "task-bound facts fresh again; resuming" if (res is None or res.ok) else "fact changed (" + "; ".join(res.missing) + "); replanning"
            if res is None or res.ok:                      # an answered request is progress: restart the planning budget
                p = getattr(self, "_prog", {}).get(t["task_id"])
                if p is not None:
                    p["t"] = time.time()
            return Command(goto=self.spec.name, update={"phase": sc.get("prev_phase") or "running",
                                                        "scratch": {"refresh": None, "resumed_at_hist": len(state.get("history") or [])},
                                                        "feedback": "" if (res is None or res.ok) else note, "route": [self.visit(note)]})
        if res.ok:
            return self.accept(state, t, res, "preconditions fresh again; accepted")
        # before accept the claim lease cannot be renewed; mid-task the keep-alive renews it, so the budget is the refresh time itself
        lease_end = (float(sc.get("since") or time.time()) + float(k.lease_s) - self.limits.lease_margin_s) if running else \
            (t["claimed_at"] + float(k.lease_s) - self.limits.lease_margin_s)
        if running and (time.time() >= lease_end or int(sc.get("calls") or 0) >= self.max_refresh_calls):
            note = "could not get a fresh " + "; ".join(res.stale) + " in time; decide what to do with what you hold"
            return Command(goto=self.spec.name, update={"phase": sc.get("prev_phase") or "running", "scratch": {"refresh": None},
                                                        "feedback": note, "route": [self.visit(note)]})
        if res.missing or time.time() >= lease_end or int(sc.get("calls") or 0) >= self.max_refresh_calls:
            why = ("stale: " if not res.missing else "not yet: ") + "; ".join(res.missing + res.stale) + \
                  ("; released before the claim lease ends (it cannot be renewed before accept)" if time.time() >= lease_end else "")
            rel = self.ho.release(t, t["token"], why)
            return Command(goto=END, update={"phase": "released", "outcome": {"status": "released", "reason": why}, "handovers": [rel],
                                             "route": [self.visit("released: " + why)]})
        req = sc.get("request")
        if req and (self.ctx.log.get(req["task"]) or {}).get("status") not in TERMINAL:     # a request is open: wait, no model call
            got = self._poll(t, min(lease_end, time.time() + 15), req["task"])
            return Command(goto=self.spec.name, update={"route": [self.visit(f"waiting for {req['kind']} {req['task']}: {got}")]})
        opts = refresh_options(self.ctx, res.stale) if self.ctx.baseline else None   # team mode: no code-listed options
        live = live_skills()
        own = [s for s in OBSERVATION_SKILLS if s in self.ctx.caps and (live is None or s in live)]
        if live is None:
            own = own + ["navigate_to"]                 # symbolic world (history): walking past reveals facts
        observe_line = ('"observe" (run one of your observation/walking skills yourself; fields skill, params), ' if own else "")
        body_note = ("" if own else "\nYour body runs no observation skill in this run.")
        hist = "\n".join(f"- {h.get('skill')} {json.dumps(h.get('params'))} -> {'OK' if h.get('ok') else 'FAILED ' + str(h.get('why'))[:160]}"
                         for h in (state.get("history") or [])[-8:]) or "nothing yet"
        rview, rcf, rkind, rwhy = self.cite_view(state)
        topcam = ("WHAT YOUR TOP CAMERA AND LIDAR MEASURE NOW:\n" + TV.text(rview, self.limits.cited_max_age_s, obs=(rcf or {}).get("obs"))
                  + "\n" + self.cite_text(rcf, rkind, rwhy) + "\n")
        prompt = f"""You are the PLANNER of the robot '{self.ctx.robot}' ({self.body_text()})
You CLAIMED task {t['task_id']} ({t['kind']}: {k.description}), params {json.dumps(t['env'])}, goal {'; '.join(k.success)}.
{"You ACCEPTED it; a fact the destination depends on is now older than its freshness bound, and Safety vetoes carrying or placing on it. Now:" if running else "Accepting requires every precondition to hold in shared memory within its freshness bound. Now:"}
STALE (too old to trust): {res.stale}
Freshness bounds (s): {json.dumps(k.freshness_s or {})}. Time left on your claim before you must release it: {lease_end - time.time():.0f} s.
{("Ways to get a fresh observation: " + json.dumps(opts) + ". ") if opts else ""}Your observation/walking skills now: {own}{"" if running else " (no manipulation before accepting)"}.{body_note}
Handover kinds other robots can do: {self.ho.kinds_text(exclude=[t['kind']])}
SHARED MEMORY (with age and observer):
{chr(10).join(M.fact_rows(self.ctx.canvas.g, time.time()))}
{topcam}WHAT YOU DID SO FAR FOR THIS: {hist}
Feedback: {state.get('feedback') or 'none'}
Choose ONE: {observe_line}"request" (offer a handover kind to the other robots; fields kind, params), "wait" (field seconds 5-30), or "release" (give the task back; field why).
Answer ONLY JSON: {{"reasoning": "<2-3 sentences>", "action": "{'observe|' if own else ''}request|wait|release", "skill": null, "params": {{}}, "frame_id": null, "kind": null, "seconds": null, "why": null}}"""
        sc["calls"] = int(sc.get("calls") or 0) + 1
        try:
            out, txt, dt = self.ctx.planner.ask_json(prompt, key="action")
        except Exception as e:
            out, txt, dt = {"action": "wait", "seconds": 10, "reasoning": f"planner unreachable: {type(e).__name__}"}, str(e), 0.0
        calls = int(state.get("planner_calls") or 0) + 1
        pdir = self.ctx.state_dir / self.ctx.robot / "planner_calls"
        pdir.mkdir(parents=True, exist_ok=True)
        (pdir / f"{t['task_id']}_refresh_{calls:02d}.txt").write_text(prompt + "\n\n===== REPLY =====\n" + txt, encoding="utf-8")
        out = out or {"action": "wait", "seconds": 5, "reasoning": "unparsable reply"}
        a = out.get("action")
        self.ctx.journal("refresh_decision", task=t["task_id"], action=a, reason=str(out.get("reasoning"))[:500], skill=out.get("skill"),
                         params=out.get("params"), handover_kind=out.get("kind"), latency_s=round(dt, 1))
        upd: Dict[str, Any] = {"planner_calls": calls, "scratch": {"refresh": sc}, "reasoning": str(out.get("reasoning"))[:800], "feedback": ""}
        if a == "observe":
            step = {"skill": out.get("skill"), "params": dict(out.get("params") or {}), "why": "refresh stale precondition"}
            if out.get("frame_id") is not None:
                step["frame_id"] = out.get("frame_id")
            agent = self.route_for(step["skill"])
            if agent is None:
                return Command(goto=self.spec.name, update={**upd, "feedback": f"no agent runs skill {step['skill']!r}"})
            step["agent"] = agent
            return Command(goto=self.team.safety.name, update={**upd, "step": step, "route": [self.visit(f"refresh: observe {step['skill']}{json.dumps(step['params'])} -> {agent}")]})
        if a == "request":
            kind = out.get("kind")
            if kind not in self.ctx.pack.handovers or kind == t["kind"]:
                return Command(goto=self.spec.name, update={**upd, "feedback": f"unknown or invalid handover kind {kind!r}"})
            try:
                params = H.subst(dict(out.get("params") or {}), t["env"])
                rec = self.ho.offer(kind, params, cause=t["task_id"], vouched=(t["payload"].get("refs") or []))
                sc["request"] = {"task": rec["task"], "kind": kind, "at": time.time()}
                return Command(goto=self.spec.name, update={**upd, "scratch": {"refresh": sc}, "handovers": [rec],
                                                            "route": [self.visit(f"refresh: requested {kind} {json.dumps(params)} from the other robots")]})
            except Exception as e:
                return Command(goto=self.spec.name, update={**upd, "feedback": f"offer refused: {type(e).__name__}: {str(e)[:200]}"})
        if a == "release":
            why = "stale: " + "; ".join(res.stale) + "; " + str(out.get("why") or "")
            rel = self.ho.release(t, t["token"], why)
            return Command(goto=END, update={**upd, "phase": "released", "outcome": {"status": "released", "reason": why}, "handovers": [rel],
                                             "route": [self.visit("released: " + why)]})
        secs = max(5.0, min(30.0, float(out.get("seconds") or 10)))
        got = self._poll(t, min(lease_end, time.time() + secs))
        return Command(goto=self.spec.name, update={**upd, "route": [self.visit(f"refresh: waited ({got})")]})
