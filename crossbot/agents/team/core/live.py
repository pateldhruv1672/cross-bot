"""Core-owned live bridge contract (CoreLiveWorldServer). Extends crossbot/runtime/physics_bridge.LiveWorldServer (not edited).

Contract (strict, the default for team runs; Dhruv 2026-11-25: never route an unsupported command to symbolic):
  * execute(robot, step): the robot MUST have a live route (--live-route robot=executor). An unrouted robot, an executor
    that is not ready (no ready.json, dead or failed state), a skill the executor does not list in ready.json "skills", or
    parameters outside what the executor accepts are REFUSED with the reason. Nothing is ever executed on the symbolic world.
  * accepted params: ready.json "accepts" {skill: {param: [allowed values]}} when the executor publishes it; otherwise the
    executor-declared binding fields in ready.json ("table": a G1 executor bound to one table refuses carry/place elsewhere).
  * the planner's arm is forwarded (cmd["arm"]).
  * results are passed through RAW: facts keep their source and gain provenance live:<executor>:<seq>; measured (incl. truth_*
    for scoring only), evidence, fallbacks and failure_reason are returned unchanged; NO symbolic bookkeeping effects.
  * ids: executor ids in results are projected onto the env pack ids the agents and task atoms use (inverse of the executor's
    ready.json entity_aliases); entities are registered from result facts with pack-declared types and the executor ids as aliases.
  * observe(robot): no symbolic observation in live mode; robots learn from their own skill results (measured facts) only.
  * the symbolic world object is kept only as the session / stop bookkeeping the WorldClient protocol needs.
strict=False restores the parent's labelled behaviour (symbolic effects after physics success) as a baseline."""
from __future__ import annotations
import threading
import json, time
from pathlib import Path
from typing import Any, Dict, Optional

from ....runtime.physics_bridge import LiveWorldServer

DEAD_STATES = ("failed", "dead", "stopped", "error")


def _finite(v) -> bool:
    try:
        import math as _m
        return v is not None and _m.isfinite(float(v)) and float(v) >= 0.0
    except Exception:
        return False


def convert_facts(res: Dict[str, Any], executor: str, project: Optional[Dict[str, str]] = None) -> list:
    """Executor facts -> memory facts. `project` maps executor entity ids to the env pack ids the agents use (inverse of the
    executor's ready.json entity_aliases); the executor's own id is kept on the fact as executor_id."""
    project = project or {}
    out = []
    for f in res.get("facts") or []:
        s, p, o = f.get("s", f.get("subject")), f.get("p", f.get("predicate")), f.get("o", f.get("obj"))
        if s is None or p is None:
            continue
        s2 = project.get(s, s) if isinstance(s, str) else s
        o2 = project.get(o, o) if isinstance(o, str) else o
        out.append({"subject": s2, "predicate": p, "obj": o2, "source": f.get("source") or "unknown", "position": f.get("position"),
                    **({"position_std": f["position_std"]} if f.get("position_std") is not None else {}),
                    "provenance": f"live:{executor}:{res.get('seq')}", "t": f.get("t"),
                    **{k: f[k] for k in ("assumed", "measured", "support_measured") if type(f.get(k)) is bool},
                    **({"executor_ids": [x for x in (s, o) if isinstance(x, str) and project.get(x, x) != x]} if (s2 != s or o2 != o) else {})})
    return out


def entities_from_facts(facts: list, types: Dict[str, str], project: Dict[str, str], executor: str, seq) -> list:
    """Every fact subject becomes a registered entity (EventLog refs need registered ids). Type comes from the pack's declared
    vocabulary (no pose); aliases are the executor's ids for it; registered_from carries the measuring result's provenance."""
    inv: Dict[str, list] = {}
    for ex_id, pid in project.items():
        inv.setdefault(pid, []).append(ex_id)
    seen, out = set(), []
    for f in facts:
        e = f["subject"]
        if not isinstance(e, str) or e in seen:
            continue
        seen.add(e)
        out.append({"id": e, "type": types.get(e, "object"), "label": e.replace("_", " "), "aliases": sorted(inv.get(e, [])),
                    "attrs": {"registered_from": {"source": f.get("source"), "provenance": f"live:{executor}:{seq}", "position": f.get("position")}}})
    return out


class CoreLiveWorldServer(LiveWorldServer):
    strict: bool = True
    sightings_lease_s: float = 10.0          # a handed-out, unacknowledged sighting is not handed out again for this long
    sightings_pending_ttl_s: float = 900.0   # an unacknowledged sighting leaves the pending buffer after this (logged expiry)
    sightings_pending_max: int = 2000        # buffer bound; beyond it the oldest unacknowledged sighting expires (logged)
    _arm: Dict[str, Any] = {}
    refused: list = []
    pack_types: Dict[str, str] = {}          # env pack id -> declared type (set by the launcher from pack priors, no poses)

    def projection(self, executor: str) -> Dict[str, str]:
        """executor id -> env pack id, from the executor's published ready.json entity_aliases {pack/caller id: executor id}.
        Only ids the pack declares are used as targets, so a generic caller alias (e.g. 'cup') never becomes a memory id."""
        rd = self.ready(executor) or {}
        out: Dict[str, str] = {}
        for caller, ex_id in (rd.get("entity_aliases") or {}).items():
            if caller in self.pack_types and ex_id not in out:
                out[ex_id] = caller
        return out

    # ---------------- capability check ----------------
    def ready(self, executor: str) -> Optional[Dict[str, Any]]:
        p = Path(self.live_dir) / executor / "ready.json"
        try:
            return json.loads(p.read_text()) if p.exists() else None
        except Exception:
            return None

    def check(self, robot: str, skill: Optional[str], params: Dict[str, Any]) -> Optional[str]:
        if robot not in self.routes:
            return f"{robot} has no live executor in this run; symbolic execution is disabled in live runs"
        ex = self.routes[robot]
        rd = self.ready(ex)
        if rd is None:
            return f"live executor {ex} is not ready (no readable ready.json in {Path(self.live_dir) / ex})"
        st = str(rd.get("state") or "").lower()
        if rd.get("go2_dead") or st in DEAD_STATES:
            return f"live executor {ex} reports state {st or 'dead'}; restart it before sending commands"
        skills = list(rd.get("skills") or [])
        if skill not in skills:
            return f"{skill} is not supported by live executor {ex} (supported: {skills})"
        acc = (rd.get("accepts") or {}).get(skill)
        if acc:
            for k, allowed in acc.items():
                if not isinstance(allowed, (list, tuple, set)):
                    # shared review E4: a malformed (non-list) accepts constraint fails closed; numeric limits live under ready.ranges
                    return f"{ex} publishes a malformed accepts constraint for {skill} {k} ({type(allowed).__name__}); command not sent"
                v = params.get(k)
                vals = v if isinstance(v, list) else [v]
                bad = [x for x in vals if x not in allowed]
                if bad:
                    return f"{ex} accepts {skill} {k} in {allowed}, got {bad}"
        elif rd.get("table") and skill in ("carry", "place"):
            dest = params.get("dest") or params.get("target")
            if dest != rd["table"]:
                return f"{ex} is bound to {rd['table']} in this run (ready.json table); {skill} to {dest} refused"
        return None

    def ready_pose_facts(self, robot: str) -> list:
        """The executor's own published pose (ready.json robot_pose_lab [x, y, yaw_deg]) as at_position(robot, pose). Source is
        what the executor declares (ready.json pose_source), else 'executor_ready'; never the symbolic world."""
        ex = self.routes.get(robot)
        rd = self.ready(ex) if ex else None
        pose = (rd or {}).get("robot_pose_lab")
        if not pose:
            return []
        return [{"subject": robot, "predicate": "at_position", "obj": [round(float(v), 4) for v in pose], "source": rd.get("pose_source") or "executor_ready",
                 "position": [float(pose[0]), float(pose[1]), 0.0],
                 "position_std": float(((rd.get("pose_estimate") or {}).get("sigma_xy_m")) or 0.05), "provenance": f"live:{ex}:ready", "t": rd.get("t_wall"),
                 # the 0.05 m default stays for existing readers (G1 publishes no pose_estimate); position_std_known tells
                 # fail-closed readers (Go2 walk gate) whether the executor actually published a finite sigma
                 # known only with a finite published sigma AND a finite publication time (no t_wall: the ingest would stamp
                 # receipt time and an old pose would look fresh)
                 "position_std_known": _finite((rd.get("pose_estimate") or {}).get("sigma_xy_m")) and _finite(rd.get("t_wall")),
                 # the executor's simulation time at this publication: lets readers measure ages in simulation time (a slow
                 # simulation stretches wall time; core/order_admission and Go2 sighting windows)
                 "t_sim": rd.get("sim_t") if _finite(rd.get("sim_t")) else None}]

    def ready_person_facts(self, robot: str, max_age_s: float = 120.0, mark: bool = False) -> list:
        """E4 contract (2026-11-27): any executor may publish anonymous person sightings from its OWN sensors in ready.json
        "person_observations": [{"xy": [x, y], "std_m", "age_s", "t_sim"?, "sensor", "confirmed", "first_seen_age_s"?}]. Each
        sighting becomes ONE sees_person(<robot>, person@<x>_<y> on a 0.5 m grid) fact with the position, its std, the frame's
        simulation time, source perception and provenance live:<executor>:ready. No identity: who the person is stays with the
        team that owns identity (go2_customer_memory).

        Delivery (perceptionGaps reviews): a sighting is identified by (robot, cell, frame t_sim); two frames in one cell are two
        sightings. Its payload is copied into a bounded PENDING buffer the first time a reader sees it and stays there, whatever
        later snapshots of ready.json say, until the reader acknowledges its memory write (op 'sightings_ack'). A handed-out
        payload is leased for sightings_lease_s (no second reader writes it meanwhile) and handed out again from the buffer when
        the lease ends unacknowledged. It leaves the buffer unacknowledged only by an explicit, logged expiry: older than
        sightings_pending_ttl_s, or the oldest entry when the buffer exceeds sightings_pending_max (calls: 'sighting_expired').
        What can be lost BEFORE the first read: the executor publishes per 0.5 m cell only its newest sighting (nav_people, last
        120 s, at most 60), refreshed in ready.json about once per simulated second; a frame replaced in that list before any
        reader read ready.json (two frames of one person in one cell between two reads, at most one read every
        CROSSBOT_SIGHTINGS_EVERY_S wall seconds per team) is never offered. Sightings without a frame time cannot be acknowledged
        and are offered on every read. mark=True keeps the old mark-on-read behaviour for callers that cannot acknowledge."""
        ex = self.routes.get(robot)
        rd = self.ready(ex) if ex else None
        lk = self.__dict__.setdefault("_sightings_lock", threading.Lock())   # the observe path and the sighting pump share the buffer
        with lk:
            return self._person_facts_locked(robot, ex, rd, max_age_s, mark)

    def _sightings_now(self) -> float:
        fn = self.__dict__.get("now_fn")                 # injectable clock (offline replays)
        return float(fn()) if callable(fn) else time.time()

    def _expire_pending(self, now_: float) -> None:
        pend = self.__dict__.setdefault("_sightings_pending", {})
        drop = [(k, "ttl") for k, v in pend.items() if now_ - v["first_t"] > self.sightings_pending_ttl_s]
        over = len(pend) - len(drop) - int(self.sightings_pending_max)
        if over > 0:
            keep = sorted((v["first_t"], k) for k, v in pend.items() if k not in {d[0] for d in drop})
            drop += [(k, "buffer_full") for _, k in keep[:over]]
        gone = self.__dict__.setdefault("_sightings_gone", {})
        for k, why in drop:
            v = pend.pop(k, None)
            if v is None:
                continue
            gone[k] = now_                                 # logged as lost once; later snapshots do not re-add it
            for k_ in [k_ for k_, t_ in gone.items() if now_ - t_ > 2.0 * self.sightings_pending_ttl_s]:
                gone.pop(k_, None)
            exp = self.__dict__.setdefault("_sightings_expired", [])
            exp.append({"key": list(k), "why": why, "handouts": v["handouts"], "first_t": v["first_t"], "t": now_})
            del exp[:-500]
            with self.lock:
                self.calls.append((k[0], "sighting_expired", f"{k[1]} t_sim={k[2]} ({why}, handed out {v['handouts']}x)", False))

    def ack_sightings(self, keys) -> int:
        """Mark sightings as stored (the caller wrote them to memory). Keys: [robot, cell, t_sim] lists from the facts' "_key"."""
        seen = self.__dict__.setdefault("_sightings_done", set())
        pend = self.__dict__.setdefault("_sightings_pending", {})
        lk = self.__dict__.setdefault("_sightings_lock", threading.Lock())
        n = 0
        with lk:
            for k in keys or []:
                try:
                    kk = (str(k[0]), str(k[1]), k[2])
                except Exception:
                    continue
                if kk[2] is None:
                    continue
                if kk not in seen:
                    seen.add(kk); n += 1
                pend.pop(kk, None)
        return n

    def _person_facts_locked(self, robot, ex, rd, max_age_s, mark=False):
        seen = self.__dict__.setdefault("_sightings_done", set())
        pend = self.__dict__.setdefault("_sightings_pending", {})
        now_ = self._sightings_now()
        out, volatile = [], []
        for o in (rd or {}).get("person_observations") or []:
            try:
                x, y = float(o["xy"][0]), float(o["xy"][1])
                age = float(o.get("age_s") or 0.0)
                if age > max_age_s:
                    continue
            except Exception:
                continue
            cell = f"person@{round(x * 2) / 2:.1f}_{round(y * 2) / 2:.1f}"
            key = (robot, cell, o.get("t_sim"))
            payload = {"_key": [robot, cell, o.get("t_sim")], "subject": robot, "predicate": "sees_person", "obj": cell,
                       "source": "perception", "position": [x, y, 0.9], "position_std": float(o.get("std_m") or 0.4),
                       "provenance": f"live:{ex}:ready", "sensor": str(o.get("sensor") or "")[:120], "t_sim": o.get("t_sim"),
                       "confirmed": bool(o.get("confirmed")), "first_seen_age_s": o.get("first_seen_age_s"),
                       "t": (float(rd["t_wall"]) - age) if rd.get("t_wall") else None}
            if o.get("t_sim") is None:                   # no frame identity: cannot be acknowledged, offered every read
                volatile.append(payload); continue
            if key in seen or key in (self.__dict__.get("_sightings_gone") or {}):
                continue
            if mark:
                seen.add(key); out.append(payload); continue
            if key not in pend:                          # first sight of this frame: its payload is kept until ACK or expiry
                pend[key] = {"fact": payload, "lease_until": 0.0, "first_t": now_, "handouts": 0}
        if not mark:
            self._expire_pending(now_)
            for key in sorted((k for k in pend if k[0] == robot), key=lambda k: pend[k]["first_t"]):
                v = pend[key]
                if v["lease_until"] > now_:              # handed to a reader that has not acknowledged yet: not twice at once
                    continue
                v["lease_until"] = now_ + self.sightings_lease_s
                v["handouts"] += 1
                out.append(dict(v["fact"]))
        return out + volatile

    def ready_person_tracks(self, robot: str) -> Dict[str, Any]:
        """livePerception: the executor's anonymous person tracks (ready.json "person_tracks", camera agent + tracker + Cosmos
        validation). Latest version per track wins: a track's payload stays pending, whatever later snapshots say, until the reader
        acknowledges that version (op 'tracks_ack'); a newer version replaces an unacknowledged older one (the track state is
        cumulative). Handed-out versions are leased like sightings. Also returns the other robots' own published poses
        (ready.json robot_pose_lab), so the reader can tell a robot from a person without simulator state."""
        ex = self.routes.get(robot)
        rd = self.ready(ex) if ex else None
        lk = self.__dict__.setdefault("_sightings_lock", threading.Lock())
        pend = self.__dict__.setdefault("_tracks_pending", {})
        done = self.__dict__.setdefault("_tracks_done", {})
        now_ = self._sightings_now()
        out = []
        with lk:
            for tr in (rd or {}).get("person_tracks") or []:
                tid, ver = str(tr.get("track_id")), int(tr.get("version") or 0)
                k = (robot, tid)
                if done.get(k, -1) >= ver:
                    continue
                cur = pend.get(k)
                if cur is None or cur["version"] < ver:
                    pend[k] = {"track": dict(tr), "version": ver, "lease_until": 0.0, "first_t": now_ if cur is None else cur["first_t"]}
            for k in [k for k in pend if k[0] == robot]:
                v = pend[k]
                if now_ - v["first_t"] > self.sightings_pending_ttl_s and v["lease_until"] <= now_:
                    pend.pop(k)
                    with self.lock:
                        self.calls.append((robot, "track_expired", f"{k[1]} v{v['version']}", False))
                    continue
                if v["lease_until"] > now_:
                    continue
                v["lease_until"] = now_ + self.sightings_lease_s
                out.append({**v["track"], "_key": [robot, k[1], v["version"]]})
        poses = {}
        for r_, ex_ in self.routes.items():
            if r_ == robot:
                continue
            try:
                p_ = (self.ready(ex_) or {}).get("robot_pose_lab")
                if p_:
                    poses[r_] = [float(p_[0]), float(p_[1])]
            except Exception:
                pass
        return {"tracks": out, "robot_poses": poses, "t_sim": (rd or {}).get("t_sim"), "backend": "live (executor ready.json person_tracks)"}

    def ack_tracks(self, keys) -> int:
        lk = self.__dict__.setdefault("_sightings_lock", threading.Lock())
        pend = self.__dict__.setdefault("_tracks_pending", {})
        done = self.__dict__.setdefault("_tracks_done", {})
        n = 0
        with lk:
            for k in keys or []:
                try:
                    kk, ver = (str(k[0]), str(k[1])), int(k[2])
                except Exception:
                    continue
                done[kk] = max(done.get(kk, -1), ver); n += 1
                if kk in pend and pend[kk]["version"] <= ver:
                    pend.pop(kk)
        return n

    # ---------------- protocol ----------------
    def handle(self, op: str, *a):
        if op == "sightings":         # perceptionGaps 3: anonymous person sightings only (E4), polled by the team's sighting pump
            robot = a[0]
            return {"facts": self.ready_person_facts(robot), "backend": "live (executor ready.json person_observations)"}
        if op == "sightings_ack":     # the caller stored these sightings in memory; only now do they leave the pending buffer
            return {"acked": self.ack_sightings(a[1] if len(a) > 1 else [])}
        if op == "tracks":            # livePerception: the camera agent's person tracks, for the team's live identity
            return self.ready_person_tracks(a[0])
        if op == "tracks_ack":
            return {"acked": self.ack_tracks(a[1] if len(a) > 1 else [])}
        if op == "sightings_stats":
            return {"pending": len(self.__dict__.get("_sightings_pending") or {}), "acked": len(self.__dict__.get("_sightings_done") or ()),
                    "expired": list(self.__dict__.get("_sightings_expired") or [])[-50:]}
        if not self.strict:
            if op == "execute" and len(a) > 1 and isinstance(a[1], dict):
                self._arm[a[0]] = a[1].get("arm")
            return super().handle(op, *a)
        if op == "observe":
            robot = a[0]
            with self.lock:
                self.calls.append((robot, "observe", None, True))
            facts = self.ready_pose_facts(robot) + self.ready_person_facts(robot)
            ex_ = self.routes.get(robot)
            rd_ = (self.ready(ex_) if ex_ else None) or {}
            # executor-published measurements the team reads as given (g1TopCamera contract): never converted to symbolic state
            view = {k: rd_.get(k) for k in ("top_view", "loaded_motion", "pose_estimate", "t_wall") if rd_.get(k) is not None}
            if ex_:
                lt_ = Path(self.live_dir) / ex_ / "top_view.json"     # the bridge writes it on every new frame; ready.json's copy lags up to 2 s
                try:
                    if lt_.exists():
                        view["top_view"] = json.loads(lt_.read_text())
                except Exception:
                    pass                                                 # partially written: keep ready.json's copy (older, judged by its own age)
                pp_ = Path(self.live_dir) / ex_ / "top_view_perceived.json"     # same-frame people + tables (skill layer 6630c49)
                try:
                    if pp_.exists():
                        view["top_view_perceived"] = json.loads(pp_.read_text())
                except Exception:
                    pass                                                 # partially written / unreadable: absent, never guessed
                view["exec_dir"] = str(Path(self.live_dir) / ex_)       # for the read-only coverage_req protocol (same machine)
            return {"entities": [], "facts": facts, "robot": robot, "executor_view": view or None,
                    "backend": "live (no symbolic observation; facts only from skill results" + (" and the executor's ready.json pose)" if facts else ")")}
        if op != "execute":
            return super().handle(op, *a)                        # hello / safe_stop / calls bookkeeping
        robot, step = a[0], dict(a[1])
        session = a[2] if len(a) > 2 else None
        with self.lock:
            if robot in self.sessions and self.sessions[robot] != session:
                return {"success": False, "failure_reason": "stale actuator session: command refused", "facts": [], "entities": [], "evidence": []}
            skill, params = self.world.params_from_step(dict(step))
        arm = step.get("arm")
        self._arm[robot] = None if arm in (None, "", "null", "none", "None") else str(arm)
        why = self.check(robot, skill, params)
        if why:
            rec = {"robot": robot, "skill": skill, "params": params, "reason": why, "t": time.time()}
            self.refused.append(rec)
            with self.lock:
                self.calls.append((robot, "refused", skill, False))
            return {"success": False, "failure_reason": "refused by live bridge: " + why, "facts": [], "entities": [], "evidence": [],
                    "skill": skill, "params": params, "backend": "live (refused, not executed)", "not_executed": True}
        ex = self.routes[robot]
        res = self._physics(ex, robot, skill, params)
        with self.lock:
            self.calls.append((robot, "execute", skill, bool(res.get("success"))))
        proj = self.projection(ex)
        facts = convert_facts(res, ex, proj)
        return {"success": bool(res.get("success")), "failure_reason": res.get("failure_reason"), "skill": skill, "params": params,
                "facts": facts, "entities": entities_from_facts(facts, self.pack_types, proj, ex, res.get("seq")), "projection": proj, "evidence": list(res.get("evidence") or []) + [f"live:{ex}:{res.get('seq')}"],
                "measured": res.get("measured"), "fallbacks": list(res.get("fallbacks") or []), "arm": res.get("arm", self._arm.get(robot)),
                "sim_time_s": (res.get("sim_t1") or 0) - (res.get("sim_t0") or 0) if res.get("sim_t1") is not None else None,
                "backend": "live:" + ex, "source": "live", "raw": res,
                "seq": res.get("seq"), "executor": ex, "t_wall": res.get("t_wall")}

    def _physics(self, executor: str, robot: str, skill: str, params: Dict[str, Any]) -> Dict[str, Any]:
        arm = self._arm.pop(robot, None)
        d = Path(self.live_dir) / executor
        (d / "cmd").mkdir(parents=True, exist_ok=True); (d / "res").mkdir(exist_ok=True)
        with self.lock:
            LiveWorldServer._seq += 1; seq = "%04d" % LiveWorldServer._seq
        cmd = {"seq": seq, "robot": robot, "skill": skill, "params": params, "arm": arm, "t_wall": time.time()}
        tmp = d / "cmd" / (seq + ".tmp"); tmp.write_text(json.dumps(cmd)); tmp.replace(d / "cmd" / (seq + ".json"))
        res_p, t0 = d / "res" / (seq + ".json"), time.time()
        while not res_p.exists():
            if time.time() - t0 > self.timeout_s:
                res = {"seq": seq, "success": False, "failure_reason": f"live executor {executor} gave no result within {self.timeout_s:.0f} s"}
                break
            time.sleep(0.2)
        else:
            res = json.loads(res_p.read_text())
        res["executor"], res["bridge_wait_s"], res["arm_sent"] = executor, round(time.time() - t0, 1), arm
        self.results.append({"robot": robot, "skill": skill, "params": params, **res})
        return res
