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
        for f in (facts if facts is not None else out.get("facts", [])) or []:
            ev = list(out.get("evidence") or []) + list(extra_evidence) + ([f"provenance:{f['provenance']}"] if f.get("provenance") else [])
            self.canvas.g.assert_fact(f["subject"], f["predicate"], f["obj"], float(f.get("t") or t), observer=f.get("observer") or self.robot,
                                      source=self._src(f), evidence=ev)
            n += 1
        return n

    def observe(self, full: bool = False) -> Dict[str, Any]:
        obs = self.c.observe_full() if full else self.c.observe()
        n = self.ingest(obs, obs.get("facts", []))
        self.calls.append({"op": "observe", "full": full, "facts": n, "t": self.clock()})
        return {**{k: v for k, v in obs.items() if k not in ("facts", "entities")}, "n_facts": n,
                "facts": obs.get("facts", [])[:50]}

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
               "fallbacks": list(out.get("fallbacks") or []), "facts_seen": list(facts)[:100], "measured": out.get("measured")}
        self.calls.append(rec)
        return rec

    def safe_stop(self):
        fn = getattr(self.c, "safe_stop", None)
        return fn() if callable(fn) else {"acknowledged": False, "reason": "backend has no safe_stop"}
