"""Symbolic bodies for unit-testing the team runner logic (no physics, no rendering, no simulator). Durations are the
W0 nominal values; every skill succeeds unless `fail` names it. NOT an evaluation: protocol v2 results come only from
Isaac bodies (team_run.py)."""
import math

LAYOUT = {"station": (5.45, 10.3), "tables": {"table_a": (1.55, 1.95), "table_b": (5.15, 1.95), "table_c": (5.25, 7.00)},
          "start": {"xarm": (5.45, 11.25), "g1": (1.85, 11.25), "go2": (0.50, 1.70)}}


def world_from_layout():
    return {"station": LAYOUT["station"], "tables": dict(LAYOUT["tables"]), "robot_pos": dict(LAYOUT["start"]), "eta": {}}


class SymbolicBody:
    def __init__(self, robot, pred, dt=1.0, fail=()):
        self.robot, self.pred, self.dt, self.fail = robot, pred, dt, set(fail)

    def _wait(self, secs):
        for _ in range(max(1, int(round(secs / self.dt)))):
            yield None

    def _go(self, agent, xy):
        p = agent.world["robot_pos"][self.robot]
        yield from self._wait(self.pred.travel(self.robot, p, xy)); agent.world["robot_pos"][self.robot] = xy

    def _get(self, agent, res):
        while not agent.acquire(res):
            yield None

    def skill(self, agent, t, now0):
        k = t["kind"]; clock = agent.L.log.now
        if k in self.fail:
            yield None; return {"ok": False, "failure": f"symbolic failure {k}"}
        if k == "brew":
            yield from self._get(agent, "outlet"); yield from self._wait(self.pred.dur["brew"] - 20.0)
            yield from self._get(agent, "handover_spot"); agent.release("outlet"); yield from self._wait(20.0)
            return {"ok": True, "evidence": ["symbolic"]}
        if k == "tray_load":
            yield from self._get(agent, "tray"); yield from self._wait(self.pred.dur["tray_load"])
            return {"ok": True, "evidence": ["symbolic"]}
        if k == "carry":
            yield from self._get(agent, "tray"); yield from self._go(agent, agent.world["station"]); yield from self._wait(self.pred.dur["pickup"])
            tbl = t["payload"]["table"]; yield from self._go(agent, agent.world["tables"][tbl])
            while not agent.table_checked(tbl, clock()):     # stale or missing check: ask for one, wait at the table
                agent.request_check(tbl, clock()); yield None
            yield from self._wait(self.pred.dur["place"]); yield from self._go(agent, agent.world["station"])
            return {"ok": True, "evidence": ["symbolic"]}
        if k == "check":
            tbl = t["payload"]["table"]; yield from self._go(agent, agent.world["tables"][tbl]); yield from self._wait(self.pred.dur["check_obs"])
            return {"ok": True, "free": True, "done_at": clock(), "evidence": ["symbolic"]}
        return {"ok": False, "failure": f"no skill {k}"}
