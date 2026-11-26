"""Tray verifier agent (G1): confirms from the robot's OWN sensing that the tray was picked, carried level and placed at
the right table. Code only; runs after pick / carry / place (core VerifierAgent, spec.after).

  pick   held by this robot (body report); both hands in contact (telemetry); level (IMU + joint-FK hand pose telemetry);
         the task's load still on it.
  carry  still held; max tilt during the walk under the limit; load on it; arrived (Navigation report).
  place  on the target and released (body report); load on it; the target is where the person is per FRESH memory.
A check without telemetry is UNMEASURED, never passed (the symbolic world has no IMU, FK or contact data). Verdicts go to
the Store ("robot", <id>, "tray") and to scratch["tray"] (read by Safety S8)."""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from crossbot.agents.team.core import VerifierAgent
from crossbot.core.world import parse_atom
from crossbot.tasks import handover as H

from . import memory as M
from .rules import demo_table


def _c(name: str, ok: Optional[bool], detail: str) -> Dict[str, Any]:
    return {"check": name, "result": "pass" if ok is True else "fail" if ok is False else "unmeasured", "detail": detail}


class G1TrayVerifier(VerifierAgent):
    def __init__(self, spec, ctx, limits):
        super().__init__(spec, ctx)
        self.limits, self.pri = limits, M.priors(ctx.pack)

    def verdict(self, state) -> Dict[str, Any]:
        ctx, me = self.ctx, self.ctx.robot
        st, res, task = state.get("step") or {}, state.get("result") or {}, state.get("task") or {}
        skill, p = st.get("skill"), st.get("params") or {}
        obj = p.get("object")
        rep = res.get("facts") or []
        val = lambda s, pr: next((f.get("obj") for f in rep if f.get("subject") == s and f.get("predicate") == pr), None)
        ctx.refresh()
        g = ctx.mem()
        tele = res.get("telemetry") or {}
        k = ctx.pack.handovers.get(task.get("kind")) if task.get("kind") else None
        params = (task.get("payload") or {}).get("params") or {}
        expected_load = []
        for a in (list(k.preconditions or []) if k else []):
            neg, pr, s, o = parse_atom(H.subst(a, params))
            if not neg and pr == "on" and o == obj and not str(s).startswith(("?", "$")):
                expected_load.append(s)
        load = sorted(f.subject for f in M.current(g) if f.predicate == "on" and f.obj == obj)
        holder = val(obj, "held_by") if rep else M.value(g, obj, "held_by")
        tilt = tele.get("tray_tilt_deg_max", tele.get("tray_tilt_deg"))
        tilt_ok = None if tilt is None else float(tilt) <= self.limits.tray_tilt_max_deg
        hands = tele.get("hands_in_contact")
        need = int(((self.pri.get(obj) or {}).get("attrs") or {}).get("min_grippers") or self.limits.min_hands_on_tray)
        nav = (state.get("scratch") or {}).get("nav") or {}
        checks: List[Dict[str, Any]] = []
        if not res.get("success"):
            checks.append(_c("skill", False, f"{skill} failed: {res.get('failure_reason')}"))
        if skill == "pick":
            checks += [_c("held", holder == me, f"held_by({obj}) = {holder} (body report)"),
                       _c("hands_in_contact", None if hands is None else int(hands) >= need, f"{hands} of {need} hands (contact telemetry)"),
                       _c("level", tilt_ok, f"tilt {tilt} deg, limit {self.limits.tray_tilt_max_deg} (IMU + joint-FK hand pose)")]
        elif skill == "carry":
            checks += [_c("held", holder == me, f"held_by({obj}) = {holder} (body report)"),
                       _c("level_during_walk", tilt_ok, f"max tilt {tilt} deg, limit {self.limits.tray_tilt_max_deg}"
                          + (f"; simulator truth {tele.get('truth_tray_tilt_deg_max')} deg (scoring only, not used)" if tele.get("truth_tray_tilt_deg_max") is not None else "")),
                       _c("arrived", nav.get("arrived"), str(nav.get("arrival")))]
        elif skill == "place":
            target = p.get("target")
            on = val(obj, "on") if rep else M.value(g, obj, "on")
            checks += [_c("on_target", on == target, f"on({obj}) = {on}, target {target} (body report)"),
                       _c("released", holder != me and on == target, f"held_by({obj}) = {holder} (body report)")]
            meas = ((res.get("physics") or {}).get("measured") or {})
            sup, rel = meas.get("support") or {}, meas.get("release") or {}
            if sup:
                checks.append(_c("stable", bool(sup.get("supported") and sup.get("hands_off") and not rel.get("blocked")),
                                 f"support {sup.get('support_z_N')} N vs tray+load weight {sup.get('tray_weight_N')} N, hands off {sup.get('hands_off')}, "
                                 f"release blocked {rel.get('blocked')} (executor contact forces)"))
            else:
                checks.append(_c("stable", None, "no support measurement in the body report"))
            person = params.get("person")
            if demo_table():
                checks.append(_c("right_table", target == demo_table(), f"placed at {target}; configured demo table {demo_table()} (fixture, DEMO-TABLE)"))
            elif person and k is not None:
                f = M.latest(g, person, "sitting_at")
                bound = (k.freshness_s or {}).get("sitting_at")
                fresh = f is not None and (bound is None or M.age_s(f) <= bound)
                checks.append(_c("right_table", bool(f is not None and f.obj == target and fresh),
                                 f"memory sitting_at({person}, {getattr(f, 'obj', None)}) age {M.age_s(f) if f else None} s (bound {bound}); placed at {target}"))
            checks.append(_c("level_at_release", tilt_ok, f"tilt {tilt} deg"))
        if obj and expected_load:
            miss = [x for x in expected_load if x not in load]
            checks.append(_c("load_on_tray", not miss, f"on {obj}: {load}; expected {expected_load}"))
        fails = [c for c in checks if c["result"] == "fail"]
        return {"t": time.time(), "skill": skill, "object": obj, "checks": checks, "telemetry": tele,
                "verdict": "fail" if fails else ("verified" if checks and all(c["result"] == "pass" for c in checks) else "pass_with_unmeasured"),
                "stop": bool(tilt is not None and float(tilt) > self.limits.tray_tilt_stop_deg)}

    def run(self, state):
        v = self.verdict(state)
        if self.ctx.store is not None:
            self.ctx.store.put(("robot", self.ctx.robot, "tray"), f"{v['skill']}-{int(v['t'] * 1000)}", v)
        text = f"{v['skill']}({v['object']}): {v['verdict']} - " + "; ".join(f"{c['check']} {c['result']} ({c['detail']})" for c in v["checks"])
        fb = state.get("feedback") or ""
        if v["verdict"] == "fail" or v["stop"]:
            fb = (fb + " Tray verifier: " + text)[:1200]
        return {"feedback": fb, "scratch": {"tray": v}, "route": [self.visit(text[:290], skill=v["skill"])]}
