"""Body adapter (symbolic-world adapter + live bridge): one robot's actuators and sensors.

Backends (all reached through the same observe()/execute(step) contract of crossbot.runtime.world_service):
  * symbolic: crossbot.runtime.world_service.WorldServer + WorldClient (privileged ground truth; labelled
    execution_mode=privileged_evaluation, facts written with source privileged_sim);
  * live: crossbot.runtime.physics_bridge.LiveWorldServer: the robot's skill call goes to a live Isaac executor
    (cmd/res protocol) before the world model changes; measured facts (perception) replace bookkeeping facts.
The launcher picks the server; robots only ever hold a WorldClient. ingest() writes results to the shared canvas with
the backend's provenance (never relabelled)."""
from __future__ import annotations
import time
from typing import Any, Dict, List, Optional


def step_for(catalog, skill: str, params: Dict[str, Any]) -> Dict[str, Any]:
    """Skill call -> body step {action, target, args} (same mapping as crossbot.runtime.robot.act)."""
    fp = catalog.get(skill).first_param()
    in_args = fp is None or isinstance(params.get(fp), list)
    return {"action": skill, "target": None if in_args else params.get(fp),
            "args": {k: v for k, v in params.items() if in_args or k != fp}}


class BodyAdapter:
    def __init__(self, client, robot: str, canvas, clock=time.time):
        self.c, self.robot, self.canvas, self.clock = client, robot, canvas, clock
        self.contract = dict(getattr(client, "contract", {}) or {})
        self.calls: List[Dict[str, Any]] = []

    @property
    def privileged(self) -> bool:
        return bool(self.contract.get("privileged"))

    def _src(self, f: Dict[str, Any]) -> str:
        return "privileged_sim" if self.privileged else (f.get("source") or "interaction")

    def ingest(self, out: Dict[str, Any], facts=None, extra_evidence=()) -> int:
        """Facts AND entities from a backend result. Entities are registered from the observation with provenance
        (issue F5): source, observer and evidence go into the entity's attrs, so planners and safety use registered ids."""
        t = self.clock()
        src = "privileged_sim" if self.privileged else (out.get("source") or "interaction")
        for e in out.get("entities", []) or []:
            attrs = dict(e.get("attrs") or {})
            old = self.canvas.g.entities.get(e.get("id"))
            if old is not None and (old.attrs or {}).get("registered_from"):
                attrs.setdefault("registered_from", old.attrs["registered_from"])
            if old is None:
                attrs.setdefault("registered_from", {"source": src, "observer": self.robot, "t": round(t, 3),
                                                     "evidence": list(out.get("evidence") or [])[:3], "position": e.get("position") or e.get("pos")})
            self.canvas.g.add_entity(**{**{k: e[k] for k in ("id", "type", "label", "aliases") if k in e}, "attrs": attrs})
        n = 0
        facts = list((facts if facts is not None else out.get("facts", [])) or [])
        # Positions first: a pose observation that detects a move closes the subject's OLD location facts (graph.ingest_observation),
        # so it must run before this receipt asserts the new location; otherwise it closes the location it reports
        # (agentic xArm run 2, place 0005: on(mug_1, coffee_machine) asserted and retracted in the same ingest).
        for f in facts:
            if f.get("position") is not None and not self.privileged and f["predicate"] not in self.OBJECT_POSITION_PREDICATES:
                ev0 = list(out.get("evidence") or []) + list(extra_evidence) + ([f"provenance:{f['provenance']}"] if f.get("provenance") else [])
                self.store_position(f, float(f.get("t") or t), ev0)
        for f in facts:
            ev = list(out.get("evidence") or []) + list(extra_evidence) + ([f"provenance:{f['provenance']}"] if f.get("provenance") else [])
            if f["predicate"] in ("at_position", "near") and (f.get("position_std") is not None or f.get("position_std_known") is False):
                # the publisher's own sigma as evidence (memory facts carry no std field); 'unknown' when the executor published
                # none (live.ready_pose_facts position_std_known False), so fail-closed readers do not take the 0.05 m default
                ev.append("position_std:unknown" if f.get("position_std_known") is False else "position_std:%.4f" % float(f["position_std"]))
            if f.get("t_sim") is not None and f["predicate"] not in self.OBJECT_POSITION_PREDICATES:
                ev.append("t_sim:%s" % f.get("t_sim"))      # publication simulation time (ready pose); sightings carry it in observed_position
            if f["predicate"] in self.OBJECT_POSITION_PREDICATES and f.get("position") is not None:
                ev.append("observed_position:%s std=%s t_sim=%s sensor=%s confirmed=%s first_seen_age_s=%s" % (
                    ",".join("%.2f" % float(v) for v in f["position"][:2]), f.get("position_std"), f.get("t_sim"),
                    str(f.get("sensor") or "")[:80], bool(f.get("confirmed")), f.get("first_seen_age_s")))
            self.canvas.g.assert_fact(f["subject"], f["predicate"], f["obj"], float(f.get("t") or t), observer=f.get("observer") or self.robot,
                                      source=self._src(f), evidence=ev,
                                       capability_context={k: f[k] for k in ("assumed", "measured", "support_measured")
                                                           if not self.privileged and type(f.get(k)) is bool})
            if f["predicate"] in self.OBJECT_POSITION_PREDICATES:
                n += 1; continue                         # the position is the SEEN person's, not the subject robot's pose
            n += 1
        return n

    OBJECT_POSITION_PREDICATES = {"sees_person"}      # fact position belongs to what was seen, never stored as the subject's pose
    NON_SENSOR_SOURCES = {"privileged_sim", "physics", "scenario", "layout", "interaction", "unknown", "launcher", "prior", "symbolic"}

    def store_position(self, f: Dict[str, Any], t: float, evidence) -> None:
        """A measured fact's position becomes a perceived pose observation of its subject in shared memory (xArm team request
        liveB_toCore #2), with the fact's own source, observer and std (default 2 cm); never written for privileged results."""
        from ....memory import spatial as S
        from ....perception import memory_bridge as MB
        desc = str(self._src(f) or "")
        base = desc.split(":", 1)[0].strip().lower()
        if f.get("measured") is False or base in self.NON_SENSOR_SOURCES:     # not a camera/depth measurement: no perceived pose
            self.calls.append({"op": "position_skipped", "entity": f.get("subject"), "reason": f"fact source {desc[:80]!r} is not a sensor measurement",
                               "t": t})
            return
        try:
            eid = f["subject"]
            ent = self.canvas.g.entities.get(eid)
            # Memory contract: an observation's source is the category 'perception'. Executors describe HOW they measured
            # (e.g. "bird-eye depth: tray floor 10.0 mm above the table plane"); that description is kept as the sensor and evidence.
            obs = S.ObjectObservation(robot=f.get("observer") or self.robot, sensor=str(f.get("sensor") or f.get("provenance") or desc[:120] or "unspecified"),
                                      stamp=t, frame_id="world", position=[float(v) for v in f["position"]][:3], label=(ent.label if ent else eid.replace("_", " ")),
                                      score=1.0, position_std=float(f.get("position_std") or 0.02), orientation=None, entity_id=eid,
                                      identity_confidence=1.0, evidence=(list(evidence)[:5] + [f"fact_source:{desc[:200]}"]), model="",
                                      source="perception")
            self.canvas.g.ingest_observation(obs, MB.frame_transform("world", t, declared_identity=True), entity_type=(ent.type if ent else "object"))
            self.calls.append({"op": "position", "entity": eid, "t": t})
        except Exception as ex:                                  # the fact itself is stored; report the missing pose
            self.calls.append({"op": "position_failed", "entity": f.get("subject"), "error": str(ex)[:200], "t": t})

    def observe(self, full: bool = False) -> Dict[str, Any]:
        obs = self.c.observe_full() if full else self.c.observe()
        allf = obs.get("facts", []) or []
        sight = [f for f in allf if isinstance(f, dict) and f.get("_key")]
        n = self.ingest(obs, [f for f in allf if not (isinstance(f, dict) and f.get("_key"))])
        n_s, err = self.ingest_sightings(obs, sight)
        n += n_s
        if err is not None:
            raise err
        self.calls.append({"op": "observe", "full": full, "facts": n, "t": self.clock()})
        return {**{k: v for k, v in obs.items() if k not in ("facts", "entities")}, "n_facts": n,
                "facts": obs.get("facts", [])[:50]}

    def ingest_sightings(self, out, facts):
        """Person sightings one by one; acknowledges exactly the ones written (perceptionGaps review). Returns (n written, first
        error or None); an unwritten sighting is handed out again after the backend's lease."""
        done, err, n = [], None, 0
        for f in facts or []:
            try:
                n += self.ingest(out, [f])
                done.append(f)
            except Exception as ex:
                err = err or ex
        self.ack_sightings(done)
        return n, err

    def ack_sightings(self, facts) -> int:
        """After a successful memory write: tell the live backend which person sightings are stored (perceptionGaps review). A
        failed write raises before this, so the same sightings are returned and written again on the next read (idempotent)."""
        keys = [f["_key"] for f in (facts or []) if isinstance(f, dict) and f.get("_key")]
        call = getattr(self.c, "_call", None)
        if not keys or not callable(call):
            return 0
        try:
            return int((call("sightings_ack", self.robot, keys) or {}).get("acked") or 0)
        except Exception as ex:                       # not acknowledged: re-sent on the next read and re-written idempotently
            self.calls.append({"op": "sightings_ack_failed", "error": str(ex)[:200], "n": len(keys), "t": self.clock()})
            return 0

    def execute(self, catalog, skill: str, params: Dict[str, Any], arm: Optional[str] = None) -> Dict[str, Any]:
        step = step_for(catalog, skill, params)
        if arm not in (None, "", "null", "none", "None"):
            step["arm"] = str(arm)                   # fixed multi-arm bodies: the planner's arm choice is executed and checked
        t0 = self.clock()
        out = self.c.execute(step)
        facts = out.get("seen_facts") or out.get("facts") or []
        n = self.ingest(out, facts) if out.get("success") else 0
        rec = {"op": "execute", "skill": skill, "params": params, "success": bool(out.get("success")),
               "failure_reason": out.get("failure_reason"), "backend": out.get("backend") or self.contract.get("backend"),
               "evidence": list(out.get("evidence") or []), "facts_written": n, "wall_s": round(self.clock() - t0, 3),
               "sim_time_s": out.get("sim_time_s"), "rules_fired": out.get("rules_fired"), "arm": out.get("arm"),
               "fallbacks": list(out.get("fallbacks") or []), "facts_seen": list(facts)[:100], "measured": out.get("measured"),
               "t_start": round(t0, 3), "t_end": round(self.clock(), 3)}       # wall times: ties a measured release to its task
        if out.get("seq") is not None and str(rec["backend"]).startswith("live:"):
            rec.update(seq=str(out["seq"]), executor=out.get("executor"), t_wall=out.get("t_wall"))
        self.calls.append(rec)
        return rec

    def safe_stop(self):
        fn = getattr(self.c, "safe_stop", None)
        return fn() if callable(fn) else {"acknowledged": False, "reason": "backend has no safe_stop"}
