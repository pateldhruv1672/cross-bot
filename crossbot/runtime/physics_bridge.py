"""Live physics bridge for the decentralized robot runtime: the same body-backend service the robots already use
(crossbot.runtime.world_service), but a robot's skill calls are executed by a LIVE Isaac Sim executor process before
anything is written to the world model.

Per execute(robot, step):
  1. the robot's own agent chose the step (nothing here decides, orders or assigns work);
  2. if the robot has a live executor, the step is sent to it as cmd/<seq>.json and the bridge waits for res/<seq>.json
     WITHOUT holding the world lock, so the other robots keep observing and acting meanwhile;
  3. physics failure -> the robot gets the failure (no world change);
     physics success -> the symbolic world applies the skill's bookkeeping effects (labelled: effects follow the physics
     success, they are not measured), then the executor's MEASURED facts (e.g. sitting_at(guest_1, table_b) from Go2's
     camera) replace the world's facts with the same subject and predicate.
Robots without a live executor keep the symbolic backend; every result carries backend = live:<executor> | symbolic.
Executor protocol: Firebase cross-bot/state/parallelRun/e2eLive/protocol (cmd/res files, ready.json, STOP)."""
from __future__ import annotations
import json, time
from pathlib import Path
from typing import Any, Dict, Optional

from .world_service import WorldServer, OBSERVE_SKILLS


class LiveWorldServer(WorldServer):
    live_dir: Optional[Path] = None
    routes: Dict[str, str] = {}
    timeout_s: float = 1800.0
    results: list = []
    _seq = 0

    def _physics(self, executor: str, robot: str, skill: str, params: Dict[str, Any]) -> Dict[str, Any]:
        d = self.live_dir / executor
        (d / "cmd").mkdir(parents=True, exist_ok=True); (d / "res").mkdir(exist_ok=True)
        with self.lock:
            LiveWorldServer._seq += 1; seq = "%04d" % LiveWorldServer._seq
        cmd = {"seq": seq, "robot": robot, "skill": skill, "params": params, "t_wall": time.time()}
        tmp = d / "cmd" / (seq + ".tmp"); tmp.write_text(json.dumps(cmd)); tmp.replace(d / "cmd" / (seq + ".json"))
        res_p, t0 = d / "res" / (seq + ".json"), time.time()
        while not res_p.exists():
            if time.time() - t0 > self.timeout_s:
                res = {"seq": seq, "success": False, "failure_reason": f"live executor {executor} gave no result within {self.timeout_s:.0f} s"}
                break
            time.sleep(0.2)
        else:
            res = json.loads(res_p.read_text())
        res["executor"], res["bridge_wait_s"] = executor, round(time.time() - t0, 1)
        self.results.append({"robot": robot, "skill": skill, "params": params, **res})
        return res

    def handle(self, op: str, *a):
        if op != "execute" or a[0] not in self.routes:
            out = super().handle(op, *a)
            if op == "execute" and isinstance(out, dict):
                out["backend"] = "symbolic (no live executor for this robot)"
            return out
        robot, step = a[0], a[1]
        session = a[2] if len(a) > 2 else None
        ex = self.routes[robot]
        with self.lock:
            if robot in self.sessions and self.sessions[robot] != session:
                self.calls.append((robot, "stale_command", step.get("action"), False))
                return {"success": False, "failure_reason": "stale actuator session: command refused (a newer runtime owns this robot)",
                        "facts": [], "entities": [], "evidence": []}
            skill, params = self.world.params_from_step(dict(step))
        res = self._physics(ex, robot, skill, params)                  # outside the lock: other robots keep going
        if not res.get("success"):
            with self.lock:
                self.calls.append((robot, "execute", skill, False))
            return {"success": False, "failure_reason": "physics (" + ex + "): " + str(res.get("failure_reason")), "facts": [], "entities": [],
                    "evidence": [f"live:{ex}:{res.get('seq')}"], "skill": skill, "params": params, "physics": res, "backend": "live:" + ex}
        with self.lock:
            out = self.world.execute(robot, dict(step))
            if not out.get("success"):
                out["failure_reason"] = "physics succeeded but the world model refused the effects: " + str(out.get("failure_reason"))
            for f in res.get("facts") or []:
                self.world.facts.remove(f["s"], f["p"], "*"); self.world.facts.add(f["s"], f["p"], f["o"])
            if res.get("facts"):
                self.world._emitted.clear()
                out["facts"] = [dict(subject=f["s"], predicate=f["p"], obj=f["o"], source=f.get("source", "perception"), position=f.get("position"))
                                for f in res["facts"]] + [x for x in out.get("facts", []) if (x["subject"], x["predicate"]) not in {(f["s"], f["p"]) for f in res["facts"]}]
            if out.get("success") and skill in OBSERVE_SKILLS:
                out["seen_facts"] = self.world.observe(robot, delta=False)["facts"]
            out["physics"], out["backend"] = res, "live:" + ex
            out["evidence"] = list(out.get("evidence") or []) + [f"live:{ex}:{res.get('seq')}"]
            self.calls.append((robot, "execute", skill, bool(out.get("success"))))
            return out
