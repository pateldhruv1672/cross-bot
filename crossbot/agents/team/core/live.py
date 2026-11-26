"""Core-owned live bridge extension: the runtime's LiveWorldServer (crossbot/runtime/physics_bridge.py, not edited) with the
planner's ARM forwarded in every executor command (readiness blocker B5, fallback F3 live side). Executors that do not honour
`arm` must say so in their result (fallbacks)."""
from __future__ import annotations
import json, time
from typing import Any, Dict

from ....runtime.physics_bridge import LiveWorldServer


class CoreLiveWorldServer(LiveWorldServer):
    _arm: Dict[str, Any] = {}

    def handle(self, op: str, *a):
        if op == "execute" and len(a) > 1 and isinstance(a[1], dict) and a[0] in self.routes:
            arm = a[1].get("arm")
            self._arm[a[0]] = None if arm in (None, "", "null", "none", "None") else str(arm)
        return super().handle(op, *a)

    def _physics(self, executor: str, robot: str, skill: str, params: Dict[str, Any]) -> Dict[str, Any]:
        arm = self._arm.pop(robot, None)
        if arm is not None:
            params = {**params, "_arm": arm}             # executors read params["_arm"] (also echoed as cmd["arm"] below)
        d = self.live_dir / executor
        (d / "cmd").mkdir(parents=True, exist_ok=True); (d / "res").mkdir(exist_ok=True)
        with self.lock:
            LiveWorldServer._seq += 1; seq = "%04d" % LiveWorldServer._seq
        cmd = {"seq": seq, "robot": robot, "skill": skill, "params": {k: v for k, v in params.items() if k != "_arm"}, "arm": arm, "t_wall": time.time()}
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
