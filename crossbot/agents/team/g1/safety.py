"""Safety agent (G1): hard rule checks on every step BEFORE it reaches Navigation or the skill layer. Code only; the
planner model cannot override a veto (core SafetyNode), it receives the reasons and plans again.

Core base rules (always on): skill on this body + arguments are REGISTERED memory entities or regions (F5: an id only
referenced by a fact is not enough; Memory audit gets it registered from an observation first), claim still mine,
operator STOP file, catalog preconditions that are memory facts.
G1 rules:
  S2 phase        while the task is claimed but not accepted (refreshing stale memory) only observation and walking.
  S4 hands        pick only with free hands and an object nobody holds.
  S5 near         pick / place / inspect only what memory says the robot is near (the object or target itself).
  S6 fresh target carry / place to the destination a freshness-bounded task fact chose (the guest's table) only while that
                  fact is still fresh AND still names this destination.
  S7 people       the destination approach point keeps the resume's human stop distance from every person in memory.
  S8 tray         no new motion while the last Tray verifier verdict demands a stop (tilt over the stop limit) or failed
                  with the tray in hand, except putting it down.
  S9 no-op        no navigate_to a place memory already says the robot is near, nor to a person sitting at the table the
                  robot is already near (carry verified arrival there: place next, no second loaded walk).
  S10 live body   only skills the live G1 executor runs (rules.live_skills); survey/inspect are not live on the G1, so a fresh
                  customer observation is requested from the Go2 (locate_person handover) instead.
  S11 loaded walk while holding the tray the only way to move is carry(object, dest) (the executor's loaded-walk skill),
                  never navigate_to.
  S13 demo        one-coffee demo (CROSSBOT_G1_DEMO_TABLE): carry/place only to the configured table; replaces S6 there.
  S12 approach    on the live body a walk must end at a stance the executor can check: to a TABLE only approach(table, side)
                  (stance from the perceived table; navigate_to / carry to a table only under the labelled baseline flag
                  CROSSBOT_G1_AUTHORED_APPROACH=1); to anything else navigate_to needs a map approach pose (the tray pickup).
  S14 G1-L1       carry and place are refused until the executor publishes loaded_motion.certified = true (fail-closed: not
                  published counts as not certified); no look_around, advance or approach while holding the tray either.
  S15 cited view  look_around, advance and approach are judged on the CITED frame (the one the decision was made on): it must
                  exist, match the step's frame_id, still be on disk with its sha256 and be at most cited_max_age_s old
                  (180 s, sized to measured planner latency; labelled).
  S19 live gate   motion also needs a LIVE frame passing the producer's unchanged 0.5 s check, and nothing worse than in the
                  cited frame (person appeared or closer, a sector's nearest return or observed floor shorter, robot moved,
                  chosen table edge moved). The live frame only vetoes; S16 and S17 hold on both frames.
  S16 advance     numeric bearing in [-180, 180] and distance in (0, 2] m; in the published sector at that bearing the floor
                  must be observed at least that far (floor_observed_to_m) and the nearest return must leave the pack's
                  clearance radius after it (plus advance_m / seen_fraction when the producer publishes them); own pose
                  sigma known and <= the pack's sigma limit (the 0.60 m walk gate, fail-closed).
  S17 approach    the table and side must be in the fresh view, the side free and seen, the stance computable from measured
                  geometry and the executor's place standoff, the stance >= the human stop distance from every person in the
                  view and in memory; same sigma gate as S16.
  S18 look_around headings 1..12, look_at [x, y] when given.
Every rule only refuses (veto-only); none proposes a step."""
from __future__ import annotations

import math
import time
from typing import Any, Dict, Optional

from crossbot.agents.team.core import SafetyNode
from crossbot.core.world import parse_atom
from crossbot.runtime import task_planner as TPL
from crossbot.tasks import handover as H

from . import memory as M
from . import topview as TV
DISPATCH_FRESH_S = 0.25     # T13-2b: preferred live-frame age at dispatch (leaves 0.25 s of the executor's 0.5 s for the hand-off; harness hand-off ~0.12 s, unmeasured in Isaac)
LIVE_WAIT_S = 2.0          # T13-2: S19 waits this long (wall) for a frame passing the unchanged 0.5 s check (coordinator v13r2Hold)
from .rules import MOBILITY_SKILLS, OBSERVATION_SKILLS, PERCEPTION_WALKS, live_skills, demo_table, authored_approach_baseline


class G1Safety(SafetyNode):
    def __init__(self, spec, ctx, limits):
        self.limits, self.pri = limits, M.priors(ctx.pack)
        super().__init__(spec, ctx, rules=[self.s2_phase, self.s4_hands, self.s5_near, self.s6_fresh_target, self.s7_people,
                                           self.s8_tray, self.s9_noop, self.s10_live_body, self.s11_loaded_walk,
                                           self.s12_approach, self.s14_loaded_motion, self.s15_view, self.s19_live_change,
                                           self.s16_advance, self.s17_approach, self.s18_look_around])

    def s2_phase(self, step, state, ctx) -> Optional[str]:
        if state.get("phase") == "refreshing" and step.get("skill") not in OBSERVATION_SKILLS + ("navigate_to", "advance", "approach"):
            return "S2 phase: the task is claimed but not accepted (preconditions being refreshed); only observing and walking are allowed"
        return None

    def s4_hands(self, step, state, ctx) -> Optional[str]:
        if step.get("skill") != "pick":
            return None
        g, obj = ctx.mem(), (step.get("params") or {}).get("object")
        mine = sorted(f.subject for f in M.current(g) if f.predicate == "held_by" and f.obj == ctx.robot)
        if mine:
            return f"S4 hands: already holding {mine}"
        h = M.value(g, obj, "held_by")
        return f"S4 hands: {obj} is held by {h}" if h is not None else None

    def s5_near(self, step, state, ctx) -> Optional[str]:
        sk, p = step.get("skill"), step.get("params") or {}
        if sk not in ("pick", "place", "inspect", "press"):
            return None
        tgt = p.get("target") if sk in ("place", "inspect") else (p.get("object") or p.get("device"))
        near = M.value(ctx.mem(), ctx.robot, "near")
        return None if (not tgt or near == tgt) else f"S5 near: memory has near({ctx.robot}, {near}), not near({ctx.robot}, {tgt}); go to {tgt} itself first"

    def s6_fresh_target(self, step, state, ctx) -> Optional[str]:
        sk, p, task = step.get("skill"), step.get("params") or {}, state.get("task") or {}
        if sk not in ("carry", "place") or task.get("kind") not in ctx.pack.handovers:
            return None
        if demo_table():                                   # S13: demo destination is the configured table only
            target = p.get("dest") if sk == "carry" else p.get("target")
            return None if target == demo_table() else (f"S13 demo destination: this run delivers only to the configured table "
                                                         f"{demo_table()} (demo fixture), not {target}")
        k = ctx.pack.handovers[task["kind"]]
        target, obj = (p.get("dest") if sk == "carry" else p.get("target")), p.get("object")
        g = ctx.mem()
        params = (task.get("payload") or {}).get("params") or task.get("env") or {}
        for a in k.preconditions or []:
            neg, pred, s, o = parse_atom(a)
            if neg or pred not in (k.freshness_s or {}) or not str(o).startswith("?"):
                continue
            var = str(o)[1:]
            r = M.freshness_check(g, [a], params, k.freshness_s, block_g=ctx.canvas.g)
            chosen, before = r.env.get(var), (task.get("env") or {}).get(var)
            places_goal = sk == "place" and any(parse_atom(x)[1] == "on" and parse_atom(x)[2] == obj and str(parse_atom(x)[3]) == "$" + var
                                                for x in k.success or [])
            if not (target in (chosen, before) or places_goal):
                continue                                  # a waypoint, not the destination that fact chose
            if r.stale or r.missing:
                return (f"S6 fresh target: {target} was chosen by {H.subst(a, params)}, which is now " + "; ".join(r.stale + r.missing)
                        + "; refresh it before taking the tray there")
            if chosen != target:
                return f"S6 fresh target: fresh memory binds {var}={chosen} ({H.subst(a, params)}), not {target}"
        return None

    def s7_people(self, step, state, ctx) -> Optional[str]:
        if step.get("skill") not in MOBILITY_SKILLS or step.get("skill") == "approach":    # approach: S17 checks the perceived stance
            return None
        p = step.get("params") or {}
        dest = p.get("dest") or p.get("target") or p.get("door")
        ap = M.approach(self.pri, dest)
        if not ap:
            return None                                   # walking up to a person or object itself: the walk policy keeps distance
        g = ctx.mem()
        for f in M.current(g):
            e = ctx.canvas.g.entities.get(f.subject)
            if f.predicate == "at_position" and e is not None and getattr(e, "type", "") == "person" and isinstance(f.obj, list):
                d = M.dist2(ap, f.obj)
                if d < self.limits.human_stop_distance_m:
                    return f"S7 people: approach point of {dest} is {d:.2f} m from {f.subject} (< {self.limits.human_stop_distance_m} m)"
        return None

    def s8_tray(self, step, state, ctx) -> Optional[str]:
        tray = (state.get("scratch") or {}).get("tray") or {}
        held = any(f.predicate == "held_by" and f.obj == ctx.robot for f in M.current(ctx.mem()))
        if (tray.get("stop") or (tray.get("verdict") == "fail" and held)) and step.get("skill") != "place":
            return f"S8 tray: last tray verdict {tray.get('verdict')} (stop={tray.get('stop')}); only putting the tray down is allowed"
        return None

    def s10_live_body(self, step, state, ctx) -> Optional[str]:
        live = live_skills()
        if live is None or step.get("skill") in live:
            return None
        hint = (" For a fresh observation of a customer, request it from the robot that perceives people (handover kind locate_person) "
                "and wait for its facts in shared memory." if step.get("skill") in OBSERVATION_SKILLS else "")
        return f"S10 live body: the live G1 executor runs only {list(live)}; {step.get('skill')} is not supported on this body." + hint

    def s11_loaded_walk(self, step, state, ctx) -> Optional[str]:
        if step.get("skill") != "navigate_to":
            return None
        mine = sorted(f.subject for f in M.current(ctx.mem()) if f.predicate == "held_by" and f.obj == ctx.robot)
        return (f"S11 loaded walk: holding {mine}; move with carry(object={mine[0]}, dest=<table>) instead of navigate_to"
                if mine else None)

    def is_table(self, ctx, eid) -> bool:
        e = ctx.canvas.g.entities.get(eid)
        typ = getattr(e, "type", None) or ((self.pri.get(eid) or {}).get("type"))
        return str(typ or "") == "table" or str(eid or "").startswith("table")

    def s12_approach(self, step, state, ctx) -> Optional[str]:
        if live_skills() is None or step.get("skill") not in ("navigate_to", "carry"):
            return None
        p = step.get("params") or {}
        tgt = p.get("dest") if step.get("skill") == "carry" else p.get("target")
        if self.is_table(ctx, tgt) and not authored_approach_baseline():
            if step.get("skill") == "carry" and p.get("side"):
                return None                               # carry to a perceived stance (S14 still refuses it while G1-L1 holds)
            return (f"S12 approach: walking to table {tgt} ends at a stance on a side of the table you perceive: approach(table={tgt}, side=<side>) "
                    f"(the authored layout pose is a baseline only)")
        if M.approach_pose(self.pri, tgt):
            return None
        g = ctx.mem()
        on_it = sorted(f.subject for f in M.current(g) if f.predicate == "on" and f.obj == tgt and M.approach_pose(self.pri, f.subject))
        table = M.value(g, tgt, "sitting_at")
        hint = (f"; objects on it with one: {on_it}" if on_it else "") + (f"; {tgt} sits at {table}" if table else "")
        return f"S12 approach: {tgt} has no map approach pose, which the live body needs to end a navigate_to" + hint

    def _view(self, ctx):
        v = TV.read(ctx)                                   # always the newest publication: the producer's freshness limit is 0.5 s
        return v, v.get("view")

    def _holding(self, ctx):
        return sorted(f.subject for f in M.current(ctx.mem()) if f.predicate == "held_by" and f.obj == ctx.robot)

    def s14_loaded_motion(self, step, state, ctx) -> Optional[str]:
        sk = step.get("skill")
        if sk in ("carry", "place"):
            v, _ = self._view(ctx)
            lm = v.get("loaded_motion")
            if not (isinstance(lm, dict) and lm.get("certified") is True):
                why = (lm or {}).get("reason") if isinstance(lm, dict) else "the executor published no loaded_motion status"
                return f"S14 G1-L1: {sk} refused, loaded motion not certified ({why})"
        if sk in ("look_around", "advance", "approach") and self._holding(ctx):
            return f"S14 G1-L1: holding {self._holding(ctx)}; {sk} moves the loaded body, which is not certified"
        return None

    def s15_view(self, step, state, ctx) -> Optional[str]:
        """Camera steps are judged on the CITED frame only (coordinator 02:44): missing, stale, mismatched, rotated out -> veto,
        never a walk on a newer view."""
        if step.get("skill") not in TV.CAMERA_STEPS:
            return None
        why = TV.cited_refusal(ctx, step, self.limits)
        return None if why is None else f"S15 cited view: {why}; {step.get('skill')} is judged only on the frame it was decided on"

    def _sigma_gate(self, ctx) -> Optional[str]:
        """Own position sigma <= the pack's walk limit (the 0.60 m gate, fail-closed). Source: the at_position fact with a
        published finite sigma (core own_sigma_known); else the pose_est sigma of the LIVE top-camera frame (the executor's own
        estimate, published with every observation since 7e89019; G1 ready.json carries no pose_estimate). Unknown refuses."""
        from crossbot.agents.team.core.predict import own_sigma_known
        try:
            from crossbot.agents.team.core.clearance import envelope
            lim = float(envelope(ctx.pack)["sigma_limit_m"])
        except Exception:
            lim = 0.6
        s, src = own_sigma_known(ctx.mem(), ctx.robot), "memory at_position"
        if s is None:
            live = (ctx.extra.get("g1_live") or {}).get("geometry") or {}
            v = (live.get("pose_est") or {}).get("sigma_xy_m")
            if v is not None and math.isfinite(float(v)):
                s, src = float(v), f"live top-camera frame {live.get('frame_id')} pose_est"
        if s is None:
            return ("own position sigma unknown (no own at_position with a finite published sigma and no live top-camera pose_est); "
                    "the walk gate is fail-closed")
        if s > lim:
            return f"own sigma {s:.2f} m ({src}) > walk limit {lim:.2f} m"
        return None

    # ---------------- advance / approach: judged on the CITED frame AND on a LIVE frame (coordinator 03:30) ----------------
    def _clearance_m(self, ctx) -> float:
        try:
            from crossbot.agents.team.core.clearance import envelope
            return float((envelope(ctx.pack).get("clearance_radius_m") or {}).get("default", 0.5))
        except Exception:
            return 0.5

    def _advance_on(self, tv, b, d, label, ctx) -> Optional[str]:
        """Sector clearance + coverage of the chosen advance on ONE frame (cited or live). Veto reason or None."""
        if tv is None:
            return f"no {label} top-camera observation"
        sec = TV.sector_for(tv, b)
        if sec is None:
            return f"no free-space sector at bearing {b:+.0f} deg in {label} frame {tv.get('frame_id')}"
        f = TV.sector_fields(sec)
        if f["floor_seen_to_m"] is None or float(f["floor_seen_to_m"]) < d:
            return (f"{label} frame {tv.get('frame_id')}: floor observed only to {f['floor_seen_to_m']} m at {float(f['bearing_deg']):+.0f} deg "
                    f"(bound {f['bound']}), asked {d} m")
        clr = self._clearance_m(ctx)
        if f["nearest_m"] is not None and d > float(f["nearest_m"]) - clr:
            return f"{label} frame {tv.get('frame_id')}: nearest return {f['nearest_m']} m ({f['bound']}) leaves less than the {clr} m clearance after {d} m"
        if f["advance_m"] is not None and float(f["advance_m"]) < d:
            return f"{label} frame {tv.get('frame_id')}: the executor admits {f['advance_m']} m in that sector, asked {d} m"
        if f["seen_fraction"] is not None and float(f["seen_fraction"]) < self.limits.min_seen_fraction:
            return f"{label} frame {tv.get('frame_id')}: only {f['seen_fraction']} of that corridor seen (needs {self.limits.min_seen_fraction})"
        cov = TV.coverage(ctx, {"kind": "advance", "bearing_deg": b, "distance_m": d, "turn_first": True}, tv.get("frame_id"),
                          self.limits.coverage_wait_s)
        ctx.journal("coverage", step="advance", frame=label, bearing_deg=b, distance_m=d, frame_id=tv.get("frame_id"),
                    result={k: cov.get(k) for k in ("status", "why", "frame_id", "seen_fraction", "samples", "unseen", "footprint")})
        if cov.get("status") != "ok" or cov.get("unseen") is None:
            return f"{label} frame {tv.get('frame_id')}: swept-volume coverage unknown ({cov.get('why') or cov.get('status')})"
        if int(cov["unseen"]) > 0:                    # E8 (coordinator 05:30): zero unseen, the executor's own rule
            return (f"{label} frame {tv.get('frame_id')}: {cov['unseen']} of {cov.get('samples')} samples of the swept volume unseen "
                    f"(seen {cov.get('seen_fraction')}; rule: none unseen)")
        return None

    def s16_advance(self, step, state, ctx) -> Optional[str]:
        if step.get("skill") != "advance":
            return None
        p = dict(step.get("params") or {})
        try:
            b, d = float(p.get("bearing_deg")), float(p.get("distance_m"))
        except Exception:
            return "S16 advance: needs numeric bearing_deg and distance_m"
        if not (-180.0 <= b <= 180.0) or not (0.05 <= d <= 1.0):
            return f"S16 advance: bearing must be in [-180, 180] deg and distance in [0.05, 1.0] m (the executor's range; got {b}, {d})"
        g = self._sigma_gate(ctx)
        if g:
            return f"S16 advance: {g}"
        why = self._advance_on(TV.cited_obs(ctx), b, d, "cited", ctx)
        if why:
            return "S16 advance: " + why
        live = (ctx.extra.get("g1_live") or {}).get("geometry")
        if live is None:
            return None            # S19 already vetoes a step without a live frame; nothing more to check here
        why = self._advance_on(live, b, d, "live", ctx)
        return ("S16 advance: " + why) if why else None

    def _approach_on(self, tv, tid, side, label, ctx) -> Optional[str]:
        """Table side + people clearance of the chosen approach on ONE frame (its own people and tables). Veto reason or None."""
        if tv is None:
            return f"no {label} observation with people and tables"
        fid = tv.get("frame_id")
        ts = TV.section(tv, "tables")
        if ts.get("status") != "ok":
            return f"tables in {label} frame {fid} are {ts.get('status')} ({ts.get('why')}); unknown"
        pp = TV.people_of(tv)
        if pp.get("status") != "ok":
            return f"people in {label} frame {fid} are {pp.get('status')} ({pp.get('why')}); clearance unknown"
        t = TV.table(tv, tid)
        if t is None:
            return f"{tid} is not among the tables of {label} frame {fid} ({[x.get('ref') for x in TV.tables_of(tv)]})"
        s = TV.side_of(t, side)
        if s is None:
            return f"side {side!r} of {tid} not in {label} frame {fid} (sides: {[x.get('side') for x in t.get('sides') or []]})"
        if s.get("free") is not True:
            return f"side {side} of {tid} is not free in {label} frame {fid} (free {s.get('free')}, clear {s.get('clear_m')} m)"
        seen = s.get("seen_fraction")
        if seen is None or float(seen) < self.limits.min_seen_fraction:
            return f"only {seen} of the space in front of {tid} {side} seen in {label} frame {fid} (needs {self.limits.min_seen_fraction})"
        stc = TV.stance(tv, tid, side)
        if stc.get("error"):
            return f"{label} frame {fid}: " + stc["error"]
        xy = stc["stance"][:2]
        for q in pp.get("items") or []:
            try:
                r_ = float(q.get("nearest_point_m", q.get("range_m"))); b_ = math.radians(float(q["bearing_deg"]))
            except Exception:
                return f"a person in {label} frame {fid} has no range/bearing; clearance cannot be checked"
            lab = TV.to_lab(tv, [r_ * math.cos(b_), r_ * math.sin(b_)])
            if lab is None:
                return f"{label} frame {fid} has people but no capture pose; clearance to them cannot be checked"
            dd = math.dist(lab, xy) - float(q.get("std_m") or 0.0)
            if dd < self.limits.human_stop_distance_m:
                return f"stance {xy} is {dd:.2f} m (minus std) from a person in {label} frame {fid} (< {self.limits.human_stop_distance_m} m)"
        return None

    def s17_approach(self, step, state, ctx) -> Optional[str]:
        if step.get("skill") != "approach":
            return None
        p = dict(step.get("params") or {})
        tid, side = p.get("table"), p.get("side")
        if not isinstance(tid, str) or not isinstance(side, str) or not tid or not side:
            return "S17 approach: needs table (entity id) and side (a side name from the view)"
        why = self._approach_on(TV.cited_obs(ctx), tid, side, "cited", ctx)
        if why:
            return "S17 approach: " + why
        lp = (ctx.extra.get("g1_live") or {}).get("people")
        if lp is not None:
            why = self._approach_on(lp, tid, side, "live", ctx)
            if why:
                return "S17 approach: " + why
        for _lab, _pf in (("decision", (ctx.extra.get("g1_cited_frame") or {}).get("people_obs")), ("live", lp)):
            _w = TV.people_unresolved(_pf, _lab)               # P1c: unmeasurable person detections refuse
            if _w:
                return "S17 approach: " + _w
        stc = TV.stance(TV.cited_obs(ctx), tid, side)
        xy = stc["stance"][:2]
        g = ctx.mem()
        for f in M.current(g):
            e = ctx.canvas.g.entities.get(f.subject)
            if f.predicate == "at_position" and e is not None and getattr(e, "type", "") == "person" and isinstance(f.obj, list):
                if M.dist2(xy, f.obj) < self.limits.human_stop_distance_m:
                    return f"S17 approach: stance {xy} is {M.dist2(xy, f.obj):.2f} m from {f.subject} in memory (< {self.limits.human_stop_distance_m} m)"
        sg = self._sigma_gate(ctx)
        return f"S17 approach: {sg}" if sg else None

    def s19_live_change(self, step, state, ctx) -> Optional[str]:
        """Motion is authorized only if, NOW, a LIVE frame passes the producer's unchanged 0.5 s freshness check and nothing got
        worse since the cited frame: a person appeared or got closer, a sector's nearest return or observed floor got shorter,
        the robot moved, or the chosen table edge moved. The live frame can only veto (coordinator 03:30)."""
        if step.get("skill") not in TV.CAMERA_STEPS:
            ctx.extra.pop("g1_live", None)
            return None
        # T13-2 (coordinator v13r2Hold): wait up to live_wait_s wall for a frame that passes the UNCHANGED 0.5 s check (and live
        # people), re-reading the executor view; then decide exactly as before. Waiting never relaxes a check.
        t_wait0 = time.time(); wait_s = float(getattr(self.limits, "live_wait_s", LIVE_WAIT_S)); reads = 0
        while True:
            view = TV.read(ctx); reads += 1
            live, lpeople, why = TV.live_frames(view, self.limits)
            # T13-2b: within the same window, prefer a just-arrived frame (age <= DISPATCH_FRESH_S) so it is still within the
            # executor's unchanged 0.5 s admission check after the hand-off; at the end of the window decide on what passes
            # the 0.5 s check exactly as before (never a new refusal, never a relaxed check)
            la = TV.age_s(live) if live is not None else None
            if (live is not None and lpeople is not None and la is not None and la <= DISPATCH_FRESH_S) or time.time() - t_wait0 >= wait_s:
                break
            time.sleep(0.05)
        ctx.journal("live_wait", step=step.get("skill"), waited_s=round(time.time() - t_wait0, 2), reads=reads, limit_s=wait_s,
                    live_age_s=(None if live is None else round(TV.age_s(live) or -1, 3)), prefer_age_s=DISPATCH_FRESH_S,
                    live_frame=(live or {}).get("frame_id"), live_people_frame=(lpeople or {}).get("frame_id"))
        ctx.extra["g1_live"] = {"geometry": live, "people": lpeople}
        c = ctx.extra.get("g1_cited_frame") or {}
        ctx.journal("dispatch_gate", step=step.get("skill"), cited_frame=c.get("frame_id"), cited_kind=c.get("kind"),
                    cited_age_s=TV.age_s(c.get("obs")), decision_latency_s=(round(time.time() - float(c["cited_at"]), 2) if c.get("cited_at") else None),
                    live_frame=(live or {}).get("frame_id"), live_age_s=TV.age_s(live), live_people_frame=(lpeople or {}).get("frame_id"),
                    live_people_age_s=TV.people_age_s(lpeople), cited_people_frame=c.get("people_frame_id"),
                    cited_people_age_s_at_decision=c.get("people_age_s"), why_no_live=why)
        if live is None:
            return f"S19 live frame: {why}; motion needs a live frame that passes the 0.5 s freshness check"
        changes = TV.change_reasons(c.get("obs"), live, lpeople, step, self.limits, cited_people=c.get("people_obs"))
        if changes:
            return "S19 changed since the cited frame: " + "; ".join(changes)
        return None

    def s18_look_around(self, step, state, ctx) -> Optional[str]:
        """look_around on the G1 is the executor's in-place turn (005d362): angle_deg 1..90 in magnitude (+ left). The turn's
        swept space must be covered on the cited AND the live frame (coverage_req kind turn; veto on unknown or low)."""
        if step.get("skill") != "look_around":
            return None
        p = dict(step.get("params") or {})
        try:
            a = float(p.get("angle_deg"))
        except Exception:
            return f"S18 look_around: needs numeric angle_deg (1..90 deg in magnitude, + left); got {p.get('angle_deg')!r}"
        if not (1.0 <= abs(a) <= 90.0):
            return f"S18 look_around: angle_deg must be 1..90 deg in magnitude (got {a})"
        for label, tv in (("cited", TV.cited_obs(ctx)), ("live", (ctx.extra.get("g1_live") or {}).get("geometry"))):
            if tv is None:
                if label == "cited":
                    return "S18 look_around: no cited top-camera observation"
                continue                      # S19 already vetoes a missing live frame
            t_req = time.time()
            cov = TV.coverage(ctx, {"kind": "turn", "angle_deg": a}, tv.get("frame_id"), self.limits.coverage_wait_s)
            # simClockTurnDiag: the executor's diagnostic-only coverage history (own frames <= 10 s sim, odometry) is journaled next to
            # the decision and never read by it; the decision below stays on the current frame's status/unseen (zero unseen).
            ctx.journal("coverage", step="look_around", frame=label, angle_deg=a, frame_id=tv.get("frame_id"),
                        result={k: cov.get(k) for k in ("status", "why", "frame_id", "seen_fraction", "samples", "unseen", "footprint")},
                        history=cov.get("history"), answer_s=round(time.time() - t_req, 3), wait_limit_s=self.limits.coverage_wait_s)
            if cov.get("status") != "ok" or cov.get("unseen") is None:
                return f"S18 look_around: turn coverage unknown on {label} frame {tv.get('frame_id')} ({cov.get('why') or cov.get('status')})"
            if int(cov["unseen"]) > 0:                # E8: zero unseen, the executor's own rule
                return (f"S18 look_around: {cov['unseen']} of {cov.get('samples')} samples of the turn's swept space unseen in {label} "
                        f"frame {tv.get('frame_id')} (seen {cov.get('seen_fraction')}; rule: none unseen)")
        return None


    def s9_noop(self, step, state, ctx) -> Optional[str]:
        g, p = ctx.mem(), step.get("params") or {}
        near = M.value(g, ctx.robot, "near")
        if step.get("skill") == "navigate_to" and near and M.value(g, p.get("target"), "sitting_at") == near:
            return (f"S9 no-op: {p.get('target')} sits at {near} and memory already has near({ctx.robot}, {near}) (arrival verified); "
                    f"do not walk again: place the tray on {near}")
        if step.get("skill") == "navigate_to" and near == p.get("target"):
            here = sorted(f.subject for f in M.current(ctx.mem()) if f.predicate == "on" and f.obj == step["params"]["target"])
            return (f"S9 no-op: memory already has near({ctx.robot}, {step['params']['target']}); moving there again changes nothing"
                    + (f". Objects on it: {here}; to pick one, navigate_to that object itself" if here else ""))
        return None
