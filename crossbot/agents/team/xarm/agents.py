"""The xArm station team: Monitor, Planner, Executor, Safety, Memory audit (5 agents) on the core API.

No recipe and no test driver: the only input is the handover task (e.g. serve one coffee for a guest). The planner plans
from the goal, the skill catalog, the pack's world rules, per-arm reach and shared memory, ONE step per call, and replans
after every result. Follow-on work (deliver_tray for G1) is decided by the planner after the goal holds (core follow_ons,
team mode; the pack emits rule only under the baseline flag, labelled F1). Every planner call, prediction, veto, handover
and fallback is journalled (local/<robot>/team_journal.jsonl) and collected by the launcher.

Monitor = the station's perception worker: the planner calls inspect(<entity>) (live executor: look with the bird-eye
D435i + ArUco fixtures + Cosmos-pointed SAM 3 cup + depth); the monitor records what changed in memory. Positions and the
station calibration it reports feed the safety agent; in live runs nothing positional comes from the pack map."""
from __future__ import annotations
import json, math, re, time
from typing import Any, Dict, List, Optional

from ..core.agents import ExecutorAgent, MemoryAuditNode, SafetyNode
from ..core.team import PlannerAgent
from .geometry import StationModel, current_facts
from .station import evaluate, distance

PRIMS = ("pick", "place", "press")
PERCEIVE = ("inspect",)
ASSUMED_FILL_PROFILE = "verified-press-assumed-fill"


def uses_assumed_fill(ctx):
    return getattr(ctx.pack, "profile", None) == ASSUMED_FILL_PROFILE


def brew_prompt(env, mount):
    cup = env.get("cup") or "<cup in slot>"
    support = env.get("support") or mount
    return (
        "\nVERIFIED PRESS / ASSUMED FILL: A press is verified by station sensor evidence, not by the command. "
        "The station waits for the full machine cycle, then records an assumption, not a liquid measurement. "
        f"For the coffee-machine press on {cup}, expect state(coffee_machine, activated), "
        f"brewed_with(coffee_machine, {cup}), and assumed_contents({cup}, coffee). Use the actual cup id, not a placeholder. "
        f"Once brewed_with and assumed_contents hold and the cup is still in the spout, choose pick with "
        f"params.for_target={support}, then place on that support as a separate step. "
        "The station table is the default; use the tray when it is the designated G1 handoff support. "
        "Observe geometry if still needed for safe motion, but never inspect or look to check liquid fill, require a fill "
        "threshold after brewing, or interpret assumed_contents as a measurement. Never press again to check or recover "
        "fill for a cup already brewed, even if assumed_contents is missing. Verify placement and gripper release separately."
    )


PLACEMENT_MEMORY_PROMPT = (
    "\nPLACEMENT MEMORY: when memory holds has_repick_pose(<object>, <support>), the station stored how that object was released on that "
    "support (the arm, its joint configurations and the cup pose seen after release). To take it again, call pick on <object> with that "
    "fact's arm (params.arm), for_target as usual; the station plans to the stored configuration, checks the cup with the cameras first "
    "and falls back to a normal perception pick if the cup moved. Do not inspect again before that pick just to find the cup. "
    "The first station inspect stores what the whole task needs (machine with spout and buttons, tray, handover coaster, cup pose and size); "
    "inspect again only if a skill result says something is missing or moved.")


def station_profile_mismatch(ctx, step, res) -> Optional[str]:
    """The station's brew profile, from its own press receipt (measured.fill_assumption.profile), when it differs from this
    run's trial profile. Under a different profile the station never publishes brewed_with / assumed_contents, so the goal
    cannot hold however often the planner inspects (agentic xArm run 4: the station ran strict because the launcher did not
    pass CROSSBOT_RUN_PROFILE; 13 more planner calls followed a verified press). None when they agree or it is not stated."""
    if step.get("skill") != "press" or not isinstance(res, dict):
        return None
    meas = res.get("measured") if isinstance(res.get("measured"), dict) else {}
    fa = meas.get("fill_assumption") if isinstance(meas.get("fill_assumption"), dict) else {}
    station = fa.get("profile")
    run = getattr(ctx.pack, "profile", None)
    if not station or not run or station == run:
        return None
    return (f"station executor runs brew profile {station!r} but this run's trial profile is {run!r}: the station will not publish "
            f"brewed_with or assumed_contents for this press (launch configuration error, not a robot failure)")


def holding_of(state, arms) -> Dict[str, Optional[str]]:
    h = dict(((state.get("scratch") or {}).get("holding")) or {})
    return {a: h.get(a) for a in arms}


def holding_after(holding, step, res, robot) -> Dict[str, Optional[str]]:
    """Per-arm occupancy after one executed station call, from that call's own receipt: the station's held field when the
    body record carries it (the arm holding the cup, or None), else the receipt's facts (a successful pick seen as
    held_by(object, robot) on an arm; a successful place of the object releases whichever arm held it unless the station
    measured it still held). Independent of the memory audit verdict, which can lag the receipt (agentic run 2: place 0005
    released the cup but the cache kept left=mug_1 and every press was vetoed)."""
    out = dict(holding)
    if not res or res.get("not_executed"):
        return out
    params = step.get("params") or {}
    obj = params.get("object")
    if "held" in res and (res["held"] is None or res["held"] in out):
        cup = obj if obj is not None else next((v for v in out.values() if v), None)
        for a in out:
            if out[a] is not None and (out[a] == cup or res["held"] is None):
                out[a] = None
        if res["held"] is not None and cup is not None:
            out[res["held"]] = cup
        return out
    if not res.get("success"):
        return out
    seen = [f for f in res.get("facts_seen") or [] if isinstance(f, dict)]
    if step.get("skill") == "pick":
        f = next((f for f in seen if (f.get("subject"), f.get("predicate"), f.get("obj")) == (obj, "held_by", robot)), None)
        arm = (f or {}).get("arm") or step.get("arm")
        if f is not None and arm in out:
            for a in out:
                if out[a] == obj:
                    out[a] = None
            out[arm] = obj
    elif step.get("skill") == "place":
        still = (res.get("measured") or {}).get("still_held_by") if isinstance(res.get("measured"), dict) else None
        if not still:
            for a in out:
                if out[a] == obj:
                    out[a] = None
    return out


CAL_NS, CAL_KEY = "station_calibration", "last"
CAL_MAX_AGE_S = 12 * 3600      # a remembered declaration older than this is not reused (env CROSSBOT_XARM_CAL_MAX_AGE_S)


def calibration_binding(ctx):
    """What a remembered calibration must match to be reused: the run (memory namespace and CROSSBOT_RUN_DIR) and the scene
    (environment pack name and profile). A store that survives into another run or station setup is never reused."""
    import os
    pack = getattr(ctx, "pack", None)
    return {"namespace": str(getattr(getattr(ctx, "canvas", None), "ns", "") or ""), "run_dir": os.environ.get("CROSSBOT_RUN_DIR") or "",
            "pack": str(getattr(pack, "name", "") or ""), "profile": str(getattr(pack, "profile", "") or ""), "robot": ctx.robot}


def _usable(ctx, rec):
    """None when the remembered record may be reused, else the reason it may not."""
    import os
    if not isinstance(rec, dict) or not rec.get("calibration"):
        return "no record"
    want, got = calibration_binding(ctx), rec.get("binding") or {}
    diff = sorted(k for k in want if got.get(k) != want[k])
    if diff:
        return "bound to another run or scene (" + ", ".join(diff) + ")"
    try:
        max_age = float(os.environ.get("CROSSBOT_XARM_CAL_MAX_AGE_S") or CAL_MAX_AGE_S)
    except ValueError:
        max_age = CAL_MAX_AGE_S
    age = time.time() - float(rec.get("t") or 0)
    if age > max_age:
        return f"older than {max_age:.0f} s ({age:.0f} s)"
    return None


def remember_calibration(ctx, cal, agent, task=None, source=None, t=None):
    """Keep the executor's last declared station calibration team-wide (e2ediag_6 F6-1). It used to live only in the
    task thread's scratch, so every new order started without it and safety vetoed the first pick. Stored as the robot's
    own memory item ("robot", <id>, "station_calibration") with its source; also cached in-process."""
    if not cal:
        return
    rec = {"calibration": cal, "source": source or "executor declaration in an inspect result (interface fact, not a memory fact)",
           "agent": agent, "task": task, "t": float(t) if t else time.time(), "binding": calibration_binding(ctx)}
    extra = getattr(ctx, "extra", None)
    prev = (extra or {}).get("xarm_station_calibration") if isinstance(extra, dict) else None
    if isinstance(extra, dict):
        extra["xarm_station_calibration"] = rec
    if prev and prev.get("calibration") == cal and prev.get("binding") == rec["binding"] and time.time() - float(prev.get("t") or 0) < 600:
        return
    if ctx.store is not None:
        try:
            ctx.store.put(("robot", ctx.robot, CAL_NS), CAL_KEY, rec)
        except Exception as e:
            ctx.journal("station_calibration_store_failed", agent=agent, error=str(e)[:200])
    ctx.journal("station_calibration_remembered", agent=agent, task=task, calibration=cal, source=rec["source"])


def preintake_calibration(ctx):
    """Calibration from the launcher's PREINTAKE station inspect (e2ediag_8 root cause a). That look runs before any task, so
    its receipt never passed through this team's monitor or audit. The launcher writes it to local/<robot>/preintake_receipt.json
    and proc puts the path in ctx.extra['preintake_receipt']. Read once per path; used only when it is this robot's own
    successful inspect inside this run's state dir and declares a calibration. Stored through remember_calibration with its
    own source label (and so with this run's binding and the max-age check)."""
    import os
    extra = getattr(ctx, "extra", None)
    path = extra.get("preintake_receipt") if isinstance(extra, dict) else None
    if not path or extra.get("xarm_preintake_checked") == str(path):
        return None
    extra["xarm_preintake_checked"] = str(path)

    def skip(why):
        ctx.journal("station_calibration_preintake_not_used", path=str(path), why=why)
        return None
    try:
        p = os.path.realpath(str(path))
        sd = os.path.realpath(str(getattr(ctx, "state_dir", "") or ""))
        if sd and os.path.commonpath([p, sd]) != sd:
            return skip("receipt is outside this run's state dir")
        with open(p, encoding="utf-8") as fh:
            doc = json.load(fh)
    except Exception as e:
        return skip(f"unreadable: {type(e).__name__}: {str(e)[:160]}")
    rc = doc.get("receipt") if isinstance(doc, dict) else None
    if not isinstance(rc, dict):
        return skip("no receipt object")
    if doc.get("robot") != ctx.robot:
        return skip(f"receipt is for {doc.get('robot')!r}, not {ctx.robot}")
    if (doc.get("skill") or rc.get("skill")) not in PERCEIVE + ("look",):
        return skip(f"receipt skill {doc.get('skill') or rc.get('skill')!r} is not a station inspect")
    if rc.get("success") is not True:
        return skip("the PREINTAKE inspect did not succeed")
    meas = rc.get("measured") or rc.get("measurements") or {}
    cal = meas.get("station_calibration") or ({"arm_bases": meas["arm_bases"], "reach_m": meas.get("reach_m")} if meas.get("arm_bases") else None)
    if not cal:
        return skip("the receipt declares no station calibration")
    t = doc.get("t") or rc.get("t")
    try:
        t = float(t) if t else os.path.getmtime(p)
    except (TypeError, ValueError, OSError):
        t = None
    remember_calibration(ctx, cal, "launcher PREINTAKE", None,
                         source=f"executor declaration in the launcher's PREINTAKE inspect({doc.get('target') or rc.get('target') or 'station'}) "
                                f"receipt ({os.path.basename(p)}; {doc.get('source') or 'launcher'}), before any task; interface fact, not a memory fact",
                         t=t)
    return extra.get("xarm_station_calibration")


def last_calibration(ctx):
    """The last declared station calibration from any earlier inspect of this team (in-process cache, else the robot's store
    item); None when none was declared in THIS run and scene, or it is older than the max age. Returns the record
    (calibration + source + t + binding). A rejected record is journalled once and never used."""
    extra = getattr(ctx, "extra", None)
    rec = extra.get("xarm_station_calibration") if isinstance(extra, dict) else None
    if rec is not None and _usable(ctx, rec):
        rec = None
    if rec is None:
        pre = preintake_calibration(ctx)
        if pre is not None and not _usable(ctx, pre):
            rec = pre
    if rec is None and ctx.store is not None:
        try:
            it = ctx.store.get(("robot", ctx.robot, CAL_NS), CAL_KEY)
            rec = getattr(it, "value", None) if it is not None else None
        except Exception:
            rec = None
        why = _usable(ctx, rec) if rec else None
        if rec and why:
            key = ("xarm_cal_rejected", why)
            if isinstance(extra, dict) and not extra.get(key):
                extra[key] = True
                ctx.journal("station_calibration_not_reused", why=why, stored_binding=rec.get("binding"), binding=calibration_binding(ctx))
            rec = None
        if rec and isinstance(extra, dict):
            extra["xarm_station_calibration"] = rec
    return rec if isinstance(rec, dict) and rec.get("calibration") else None


def station_view(ctx, model, state):
    sc = state.get("scratch") or {}
    poses = dict(sc.get("poses") or {})
    cal, cal_from = sc.get("calibration"), "this task"
    if not cal:
        rec = last_calibration(ctx)
        cal, cal_from = (rec or {}).get("calibration"), ("earlier inspect (team memory)" if rec else None)
    arms = model.arms(cal)
    g = ctx.mem()
    facts = current_facts(g)
    holding = holding_of(state, arms)
    ids = model.station_ids(ctx.memory_ids() | set(model.pri), poses)
    held_mem = sorted(s for s, p, o in facts if p == "held_by" and o == ctx.robot)
    unknown = [o for o in held_mem if o not in holding.values()]
    return {"facts": facts, "holding": holding, "ids": ids, "points": model.points(facts, holding, ids, arms, poses),
            "attrs": model.attrs(ids), "unknown": unknown, "arms": arms, "poses": poses, "calibration_from": cal_from}


def expect_list(x) -> List[str]:
    """Planner 'expect' as atoms: accepts a list of strings or one string with ';'-separated atoms."""
    if isinstance(x, str):
        x = x.split(";")
    return [s.strip() for s in (x or []) if isinstance(s, str) and s.strip()]


def catalog_effects(ctx, step):
    out = []
    spec = ctx.catalog.get(step.get("skill"))
    for c in getattr(spec, "effects", []) or []:
        if c.derived:
            continue
        p, a, b = c.bind(dict(step.get("params") or {}), ctx.robot)
        out.append(("not " if c.negated else "") + f"{p}({a}, {b})")
    return out


class XarmPlanner(PlannerAgent):
    max_fails = 3          # safety stop only; no call or step budget (Dhruv 2026-11-26 00:39)

    def __init__(self, spec, ctx, model):
        super().__init__(spec, ctx)
        self.model = model

    team_monitor = None    # set by build_team: this team's XarmMonitor (accept-time re-observation)

    def reobserve_for_accept(self, task):
        """Accept-time cup check (core order admission, cup checked by the station): returns a callable(task) that runs ONE
        inspect of the station through this team's own monitor (executes on the body with the claim's fencing token and
        journals monitor_changes). Core calls it at most once, after the claim, only when no measured cup passes. None when
        the robot cannot inspect or no monitor is wired. The operator stop file is honoured. Calibration and poses reported
        by this look are not copied into the planner's scratch (no audit runs here); the monitor keeps the calibration team-wide."""
        if "inspect" not in self.ctx.caps or self.team_monitor is None:
            return None
        def _reobserve(t):
            from ..core.agents import SafetyNode
            step = {"skill": "inspect", "params": {"target": self.model.mount}, "arm": None, "agent": self.team_monitor.name,
                    "why": "accept-time cup check (no measured cup passed)"}
            st = {"task": t, "step": step, "history": []}
            stop = SafetyNode.rule_stop(step, st, self.ctx)
            if stop:
                return f"inspect({self.model.mount}) not run: {stop}"
            self.ctx.journal("accept_reobserve", agent=self.name, task=(t or {}).get("task_id"), step=step)
            out = self.team_monitor.run(st)
            r = out.get("result") or {}
            return f"inspect({self.model.mount}): " + ("ok" if r.get("success") else str(r.get("failure_reason")))
        return _reobserve

    def publish_delivery_outcome(self, task, status):
        # Core calls this after the terminal transition, before planner follow-ons.
        from .brew_receipt import PROFILE, write_receipt
        if getattr(self.ctx.pack, "profile", None) == PROFILE and task.get("kind") == "serve_coffee":
            try:
                write_receipt(self.ctx, task, status)
            except Exception as ex:
                self.ctx.journal("brew_receipt_error", task=task.get("task_id"), error=f"{type(ex).__name__}: {str(ex)[:200]}")
        return super().publish_delivery_outcome(task, status)

    def required_ids(self, state):
        """Entities the goal, the task parameters or the world rules name (ground ids only)."""
        t = state.get("task") or {}
        pay = t.get("payload") or {}
        out = set(v for v in dict(pay.get("params") or t.get("params") or {}).values() if isinstance(v, str))
        for c in list(pay.get("success") or []) + list(pay.get("goal") or []):
            out |= set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", str(c).split("(", 1)[-1]))
        for _, ifs, thens in self.model.rules:
            for _, _, x, y in list(ifs) + list(thens):
                out |= {z for z in (x, y) if isinstance(z, str) and not z.startswith("?")}
        known = self.ctx.memory_ids() | set(self.model.pri)
        cand = [e for e in out if e in known and e != self.ctx.robot]
        types = self.model.attrs(cand)
        return sorted(e for e in cand if types.get(e, {}).get("_type") not in ("person", "robot", "place", "dock", "region"))

    def body_text(self, state) -> str:
        v = station_view(self.ctx, self.model, state)
        arms, pts, attrs = v["arms"], v["points"], v["attrs"]
        if not arms:
            return (f"{self.ctx.robot} is a fixed two-arm station. Its arm calibration has not been reported yet and no object positions "
                    f"have been perceived: use inspect on the station ({self.model.mount}) before any pick, place or press. The executor "
                    f"declares the calibration in the inspect result; it is not a memory fact, so never put it in \"expect\" "
                    f"(no state(..., calibrated) atom exists).")
        rows = []
        for e in sorted(pts):
            cells = [f"{arm} {distance(a, pts[e]):.2f} m " + ("REACHABLE" if distance(a, pts[e]) <= a.reach else "out of reach") for arm, a in arms.items()]
            kind = attrs.get(e, {}).get("_type") or "?"
            sup = "; can hold objects placed on it" if attrs.get(e, {}).get("support") is True else ""
            rows.append(f"- {e} ({kind}{sup}): " + ", ".join(cells))
        hold = ", ".join(f"arm '{arm}' holds {v['holding'][arm] or 'nothing'}" for arm in arms)
        both = [e for e in pts if all(distance(a, pts[e]) <= a.reach for a in arms.values()) and attrs.get(e, {}).get("support") is True]
        table = f"\nThe station table itself ({self.model.mount}) is a support: name it as the target or for_target to put an object back on the table. The station picks a free spot, inside every arm's reach when there is one, and the place result says which arms reach it (reachable_by on the on fact); an arm that does not reach that spot cannot pick from it." if self.model.live and self.model.mount else ""
        unseen = [e for e in self.required_ids(state) if e not in pts]
        reach = ", ".join(f"{arm} {a.reach:.2f} m" for arm, a in arms.items())
        return (f"{self.ctx.robot} is a fixed station with {len(arms)} arms (reach: {reach}). Every pick, place and press is done by ONE named "
                f"arm (give \"arm\"), and only at entities that arm REACHES in the table below (distances from the arm base to the perceived "
                f"position). An arm holding something cannot press and cannot pick. There is no hand-to-hand pass in the air: to move an object "
                f"from one arm to the other, one arm places it on a support both arms reach and the other arm picks it there. Pressing a device only "
                f"has the effect a world rule describes if the rule's other conditions hold at the moment of the press. inspect(<entity>) perceives "
                f"an entity and records its position.\nGrippers: {hold}.\nPERCEIVED ENTITIES (distance per arm):\n" + "\n".join(rows) +
                f"\nSupports both arms reach (for passing an object between arms): {', '.join(sorted(both)) or 'none'}" +
                (f"\nNAMED BY THE GOAL OR THE WORLD RULES BUT NOT PERCEIVED YET (no position, so no arm can use them until you inspect them): "
                 f"{', '.join(unseen)}" if unseen else "") +
                (f"\nUNRESOLVED: memory says you hold {v['unknown']} but no arm is recorded for it." if v["unknown"] else "") + table)


    def expect_predicates(self):
        """Predicates any team member can observe: current memory facts, catalog effects and world-rule atoms."""
        preds = {p for _, p, _ in current_facts(self.ctx.mem())}
        for name in PERCEIVE + PRIMS:
            spec = self.ctx.catalog.get(name)
            preds |= {getattr(c, "predicate", None) or getattr(c, "pred", None) for c in (getattr(spec, "effects", None) or []) if not getattr(c, "derived", False)}
        for _, ifs, thens in self.model.rules:
            preds |= {p for _, p, _, _ in list(ifs) + list(thens)}
        if self.model.live and uses_assumed_fill(self.ctx):
            preds.update(("brewed_with", "assumed_contents"))
        if self.model.live:
            preds.add("has_repick_pose")        # published by a verified place (placement memory)
        return sorted(p for p in preds if isinstance(p, str) and p)

    def prompt(self, state, check) -> str:
        from ....runtime import task_planner as TPL
        t, k = state["task"], self.kind(state)
        skills = [s for s in PERCEIVE + PRIMS if s in self.ctx.caps]
        fb = state.get("feedback") or ""
        hist = state.get("history") or []
        if not check.ok and hist:
            fb += " Memory check: the goal is NOT yet verified (missing: " + "; ".join(check.missing + check.stale) + ")."
        base = TPL.build_prompt(self.ctx.robot, t["kind"], k, t["env"], TPL.skills_text(self.ctx.catalog, skills), TPL.rules_text(self.ctx.pack),
                                self.body_text(state), TPL.facts_text(self.ctx.mem()), hist, fb.strip())
        base = base.replace("<2-4 sentences: why this order>", "<why this is the next step>")
        base += ("\nOnly the FIRST step of your plan runs; you are asked again with the new memory after it. Return exactly ONE step "
                 "(the next one) in plan. Use only the distances and REACHABLE marks above; "
                 "Do not guess positions. Give \"expect\" inside the step as a JSON list of strings. \"expect\" names only memory facts "
                 "(pred(a, b)) that perception or the world rules publish; the station calibration is declared in skill results, not a "
                 "memory fact, so do not expect it. Use only these predicates in \"expect\" (the ones memory, the skill effects and the world "
                 "rules use): " + ", ".join(self.expect_predicates()) + ". A predicate outside this list is never published, so the step "
                 "would count as unverified and could not be repeated.")
        pick = self.ctx.catalog.get("pick")
        if self.model.live and "for_target" in (getattr(pick, "optional", ()) or ()):
            base += ("\nA pick from a table or other flat support MUST include params.for_target (the station refuses it otherwise): the support you intend "
                     "to place the object on next. Choose it from the goal, world rules and measured reach; the same arm "
                     "must reach both the object and that support. If the destination pose is missing, inspect it first. "
                     "The station derives the grasp from that destination; for_target is not a way to reuse an earlier grasp. "
                     "It is never the receptacle the object stands in now (a machine slot holds one object: the object cannot be "
                     "placed back into the slot it occupies); a flat support such as the station table may be named again to move the "
                     "object to another spot on it. From the machine slot the argument is optional "
                     "unless the active brew policy requires a destination for the brewed cup.")
        if self.model.live and t["kind"] == "serve_coffee" and uses_assumed_fill(self.ctx):
            base += brew_prompt(t["env"], self.model.mount)
        if self.model.live:
            base += PLACEMENT_MEMORY_PROMPT
        return base + (f"\n\nYOUR TEAM (agents inside this robot; you are its planner):\n{self.team_text()}\n"
                       f"The core checks only the step you choose against shared memory and declared rules, then safety can veto it before execution. The memory audit then "
                       f"checks that what you expected really happened. In every plan step also give \"expect\": the facts you predict will hold "
                       f"right after it, as pred(a, b) strings. Use the fewest steps. When your goal holds, return an empty plan; work for other "
                       f"robots is decided after your goal is verified.")


class XarmSafety(SafetyNode):
    """Hard checks before motion. Base rules (skill/args, claim, stop file, memory preconditions) + station_rule: per-arm reach
    against the SELECTED arm, gripper/held object, payload, placement support and occupancy, press preconditions from the world
    rules (dispense without receptacle), collision clearance. A missing arm is filled only when exactly one arm passes every check.
    Unknown geometry (live: no declared calibration or no perceived position) is a veto. Logs the step's prediction."""

    def __init__(self, spec, ctx, model, live: bool = False):
        self.model, self.live = model, live
        self._clearance_noted = set()
        super().__init__(spec, ctx, rules=[self.station_rule])

    def _clearance(self, step, state):
        if not self.live:
            return True                     # symbolic history only: no swept-volume model (labelled in the verdict)
        task = (state.get("task") or {}).get("task_id")
        if task not in self._clearance_noted:
            self._clearance_noted.add(task)
            self.ctx.fallback("XS1", "xarm_safety.clearance", "safety cannot pre-check swept-volume collisions; motion relies on the "
                              "executor's collision-checked cuRobo plan, which refuses when no collision-free plan exists", task=task)
        return True

    def check(self, step, state):
        v = station_view(self.ctx, self.model, state)
        if not v["arms"]:
            return ["station arm calibration not declared by the executor yet; inspect the station first"]
        if v["unknown"]:
            return [f"gripper state unknown: memory says {self.ctx.robot} holds {v['unknown']} but no arm is recorded; reconcile first"]
        facts = v["facts"]
        # every entity the team knows (shared memory + pack), so an id without a perceived position is reported as such
        known = sorted(e for e in (self.ctx.memory_ids() | set(self.model.pri)) if e != self.ctx.robot)
        attrs = {**self.model.attrs(known), **v["attrs"]}
        table = {self.model.mount} if self.live and self.model.mount in attrs else set()
        sk, params = step.get("skill"), dict(step.get("params") or {})
        if self.live and uses_assumed_fill(self.ctx):
            device = params.get("device") if sk == "press" else "coffee_machine"
            brewed_in_slot = sorted(cup for cup, p, where in facts if p == "on" and where == device
                                    and isinstance(cup, str) and (device, "brewed_with", cup) in facts)
            if sk == "press" and brewed_in_slot:
                return [f"refusing repeat press: {device} already brewed the cup in its slot ({', '.join(brewed_in_slot)}); "
                        "fill is assumed, not measured, and must not be checked by pressing again"]
            if sk == "pick" and params.get("object") in brewed_in_slot and not params.get("for_target"):
                return ["pick of a brewed cup from the spout needs params.for_target: name the designated support"]
        if self.live and sk == "pick":
            obj, ft = params.get("object"), params.get("for_target")
            sup = next((o for s, p, o in facts if s == obj and p in ("on", "inside")), None)
            pe = self.model.pri.get(sup) if sup else None
            slot = attrs.get(sup, {}).get("_type") == "device" or (pe is not None and getattr(pe, "place_point", None) is not None)
            if ft and sup and ft == sup and slot:
                # agentic run 7, 0011: after two failed re-picks the planner asked pick(mug_1, for_target=coffee_machine) with the
                # cup already in the slot, to "reuse the brew grasp". A receptacle (device or declared place point) holds the one
                # object; it cannot be its next destination. A flat support (station table) stays allowed: the station picks
                # another free spot on it, which is how an object is moved within reach of the other arm.
                return [f"pick of {obj} for_target {ft}: memory has {obj} on {sup} now, and a receptacle cannot be the next "
                        f"destination of the object already in it; for_target names where {obj} goes next"]
        if self.live and sk == "pick" and not params.get("for_target"):
            obj = params.get("object")
            sup = next((o for s, p, o in facts if s == obj and p in ("on", "inside")), None)
            pe = self.model.pri.get(sup) if sup else None
            slot = attrs.get(sup, {}).get("_type") == "device" or (pe is not None and getattr(pe, "place_point", None) is not None)
            if not slot:
                return [f"pick from a table surface needs params.for_target: the support you will place {obj} on next "
                        f"(the station chooses the grasp so that place is plannable); only a pick from a machine slot may omit it"]

        def placement_ok(obj, target):
            a = attrs.get(target, {})
            if a.get("support") is not True or target == obj:
                return False
            if a.get("_type") in ("device", "surface", "object"):
                return not any(s != obj and p in ("on", "inside") and o == target for s, p, o in facts)
            return True
        return evaluate(step, arms=v["arms"], points=v["points"], occupied=v["holding"], facts=facts, attrs=attrs,
                        lease_ok=True, stopped=False, clearance=lambda s: self._clearance(s, state),
                        press_requirements=lambda d: not self.model.activation(d, facts)[0], placement_ok=placement_ok,
                        table_supports=frozenset(table))

    def station_rule(self, step, state, ctx):
        sk = step.get("skill")
        if sk in PERCEIVE:
            return None
        if sk not in PRIMS:
            return f"{sk} is not a station primitive ({', '.join(PERCEIVE + PRIMS)})"
        errs = self.check(step, state)
        if errs and sk == "press":
            errs += self.model.activation(step["params"].get("device"), current_facts(ctx.mem()))[0]
        return "; ".join(dict.fromkeys(errs)) or None

    def run(self, state):
        step = dict(state["step"])
        resolved = None
        if step.get("skill") in PRIMS and step.get("arm") not in ("left", "right"):
            arms = station_view(self.ctx, self.model, state)["arms"]
            ok_arms = [a for a in arms if not self.check({**step, "arm": a}, state)]
            if len(ok_arms) == 1:
                resolved = ok_arms[0]; step["arm"] = resolved
        out = super().run({**state, "step": step})
        if resolved:
            out["step"] = step
            self.ctx.journal("arm_resolved_by_safety", agent=self.name, skill=step["skill"], arm=resolved)
        v = out.get("verdict") or {}
        rule_eff = []
        if v.get("ok") and step.get("skill") == "press":
            rule_eff = sorted([list(e) for e in self.model.activation(step["params"]["device"], current_facts(self.ctx.mem()))[1]])
        if v.get("ok"):
            pred = {"catalog_effects": catalog_effects(self.ctx, step), "rule_effects": [f"{p}({s}, {o})" for s, p, o in rule_eff],
                    "planner_expect": expect_list(step.get("expect"))}
            out["scratch"] = {"expect_rule_effects": rule_eff, "prediction": pred}
            self.ctx.journal("prediction", agent=self.name, task=(state.get("task") or {}).get("task_id"), step=step, **pred)
        out["verdict"] = {**v, "clearance": "live: executor's collision-checked plan (XS1)" if self.live else "symbolic: no swept-volume model (history only)"}
        self.ctx.journal("safety_verdict", agent=self.name, task=(state.get("task") or {}).get("task_id"), step=step, ok=v.get("ok"), vetoes=v.get("vetoes"))
        return out


class XarmExecutor(ExecutorAgent):
    """Calls ONE primitive (pick/place/press) through the core live bridge with the arm the safety agent approved."""
    approach_first = False

    def run(self, state):
        out = super().run(state)
        res = out.get("result") or {}
        from .brew_receipt import PROFILE, claim_key
        task = state.get("task") or {}
        if getattr(self.ctx.pack, "profile", None) == PROFILE and task.get("kind") == "serve_coffee" and res.get("task_id") == task.get("task_id"):
            # Core returns the very record it appended; bind it before any subsequent graph node runs.
            res["brew_claim"] = claim_key(task.get("token"))
        self.ctx.journal("executor_call", agent=self.name, task=(state.get("task") or {}).get("task_id"), step=state.get("step"),
                         success=res.get("success"), failure_reason=res.get("failure_reason"), backend=res.get("backend"), arm=res.get("arm"))
        return out


class XarmMonitor(ExecutorAgent):
    """Station perception worker (handles inspect). Runs the perception primitive on the body (live: the executor's look),
    then records the fact-level changes it caused in shared memory."""
    approach_first = False

    def run(self, state):
        self.ctx.refresh()
        before = current_facts(self.ctx.mem())
        out = super().run(state)
        self.ctx.refresh()
        after = current_facts(self.ctx.mem())
        added, removed = sorted(map(list, after - before)), sorted(map(list, before - after))
        res = out.get("result") or {}
        meas = res.get("measured") or {}
        remember_calibration(self.ctx, meas.get("station_calibration") or ({"arm_bases": meas["arm_bases"], "reach_m": meas.get("reach_m")}
                                                                          if meas.get("arm_bases") else None),
                             self.name, (state.get("task") or {}).get("task_id"))
        self.ctx.journal("monitor_changes", agent=self.name, task=(state.get("task") or {}).get("task_id"), step=state.get("step"),
                         success=res.get("success"), added=added[:30], removed=removed[:30], failure_reason=res.get("failure_reason"))
        out["observations"] = [{"agent": self.name, "t": round(time.time(), 3), "added": added[:30], "removed": removed[:30]}]
        return out


class XarmAudit(MemoryAuditNode):
    """Catalog AND world-rule effects vs fresh memory; prediction check; the per-arm gripper record changes only on verified
    effects; perceived positions and the executor's declared calibration are taken from the skill result (source kept)."""
    def __init__(self, spec, ctx, model):
        super().__init__(spec, ctx)
        self.model = model

    def run(self, state):
        out = super().run(state)
        step, res = state["step"], state.get("result") or {}
        sc = state.get("scratch") or {}
        entry = out["history"][0]
        g = self.ctx.mem()
        missing_rule = []
        for s, p, o in (sc.get("expect_rule_effects") or []):
            f = g.current(s, p)
            if f is None or str(f.obj) != str(o):
                missing_rule.append(f"{p}({s}, {o}) (world rule effect of {step['skill']})")
        # perceived positions + declared calibration from the result (never from the pack map in live runs)
        poses = dict(sc.get("poses") or {})
        for f in res.get("facts_seen") or []:
            pos = f.get("position")
            if isinstance(pos, (list, tuple)) and len(pos) == 3 and isinstance(f.get("subject"), str):
                poses[f["subject"]] = {"position": [float(x) for x in pos], "source": f.get("source"), "t": f.get("t") or time.time(),
                                       "provenance": f.get("provenance")}
        prof_err = station_profile_mismatch(self.ctx, step, res)
        if prof_err:                                  # listed, never silent: the brew facts this step expects cannot appear
            self.ctx.fallback("XARM-STATION-PROFILE", "xarm_audit", prof_err)
            entry = {**entry, "ok": False, "why": "; ".join([x for x in [entry.get("why")] if x] + [prof_err])[:400]}
            out["feedback"] = ((out.get("feedback") or "") + " Memory audit: " + prof_err).strip()
        meas = res.get("measured") or {}
        if isinstance(meas, dict) and isinstance(meas.get("segmenter"), dict):     # which segmenter produced the perceived facts (SAM 3)
            self.ctx.journal("perception_provenance", agent=self.name, task=(state.get("task") or {}).get("task_id"), skill=step.get("skill"),
                             seq=res.get("seq"), segmenter=meas["segmenter"])
        cal = meas.get("station_calibration") or ({"arm_bases": meas["arm_bases"], "reach_m": meas.get("reach_m")} if meas.get("arm_bases") else None)
        arms = self.model.arms(cal or sc.get("calibration"))
        holding = holding_of(state, arms or {"left": None, "right": None})
        if missing_rule:
            entry = {**entry, "ok": False, "why": "; ".join([x for x in [entry.get("why")] if x] + ["expected but not observed: " + "; ".join(missing_rule)])[:400]}
            conflict = f"{step['skill']}{json.dumps(step.get('params'))} reported {'success' if res.get('success') else 'failure'} but memory lacks " + "; ".join(missing_rule)
            if self.ctx.store is not None:
                self.ctx.store.put(("world", "conflicts"), f"{(state.get('task') or {}).get('task_id', 'duty')}:rule:{int(time.time() * 1000)}",
                                   {"robot": self.ctx.robot, "agent": self.name, "conflict": conflict, "t": time.time()})
            out["feedback"] = ((out.get("feedback") or "") + " Memory audit: " + conflict).strip()
            out["fails_in_row"] = int(state.get("fails_in_row") or 0) + 1
        before = dict(holding)
        holding = holding_after(holding, step, res, self.ctx.robot)    # the one place arm occupancy changes
        if holding != before:
            self.ctx.journal("holding_update", agent=self.name, task=(state.get("task") or {}).get("task_id"), skill=step.get("skill"),
                             before=before, after=holding, held=res.get("held", "not transported"), seq=res.get("seq"))
        pred = sc.get("prediction") or {}
        exp = expect_list(pred.get("planner_expect"))
        held = []
        for atom in exp:
            try:
                from ....core.world import parse_atom
                neg, p, a, b = parse_atom(atom)
                f = g.current(a, p)
                held.append({"atom": atom, "holds": (f is not None and (b in (None, "*") or str(f.obj) == str(b))) != neg})
            except Exception:
                held.append({"atom": atom, "holds": None})
        self.ctx.journal("prediction_check", agent=self.name, task=(state.get("task") or {}).get("task_id"), step=step,
                         planner_expect=held, rule_effects_missing=missing_rule, ok=entry.get("ok"))
        out["history"] = [entry]
        upd = {"holding": holding, "expect_rule_effects": [], "poses": poses}
        if cal:
            upd["calibration"] = cal
            self.ctx.journal("station_calibration", agent=self.name, calibration=cal, source="executor declaration (interface fact)")
            remember_calibration(self.ctx, cal, self.name, (state.get("task") or {}).get("task_id"))
        out["scratch"] = upd
        self.ctx.journal("audit", agent=self.name, task=(state.get("task") or {}).get("task_id"), step=step, ok=entry.get("ok"),
                         why=entry.get("why"), holding=holding, n_poses=len(poses))
        return out
