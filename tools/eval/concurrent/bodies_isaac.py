"""Isaac bodies for the concurrent team runner (protocol v2). Each body turns a claimed ledger task into the robot's
own components inside its greenlet in the single Isaac process (tools/datagen/multitable.py scheduling: ep.step()
switches greenlets; physics is global). Simulator truth is never given to the agents; StageCheck (evaluation-only
truth) decides component outcomes exactly as in protocol v1.

Status 2026-11-24: XArmBody maps brew / tray_load onto the v1 harness components (tools/eval/northstar/harness.py),
with shared-resource leases taken around the stages that use them. G1Body and Go2Body are NOT PORTED: their
controllers (g1/tray-carry, go2/stock-controller) have never run in the coffee_lab scene with the station
(TEAM_RUNNER_DESIGN.md section 6); they raise so that no protocol-v2 run can start with a stand-in."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "northstar"), os.path.join(HERE, "..", "..", "datagen")]


class XArmBody:
    """Arm A (`a_arm`) brews and places the cup on the handover spot; arm B (`b_arm`) moves it to the tray.
    components: stage -> component name chosen per stage (C4-style card choice happens in HarnessRun.choose)."""

    def __init__(self, ep, a_arm, b_arm, choose, servers=None):
        self.ep, self.a, self.b, self.choose, self.servers = ep, a_arm, b_arm, choose, servers or {}

    def _stage(self, agent, stage, params=None):
        import harness as HN
        comp = self.choose(stage)
        p = dict(params or {}); p["_servers"] = self.servers
        r = HN.run_component(comp, stage, self.ep, self.a, self.b, p)
        agent.M.log(kind="stage", robot=agent.name, stage=stage, component=comp, ok=r["ok"], failure=r.get("failure"), sim_s=r.get("sim_s"))
        return r

    def _get(self, agent, res):
        while not agent.acquire(res):
            self.ep.step(1)              # cooperative wait: one physics tick, other robots' greenlets run
            yield None

    def skill(self, agent, t, now0):
        import harness as HN
        if t["kind"] == "brew":
            yield from self._get(agent, "outlet")
            for st in ("S1", "S2"):
                r = self._stage(agent, st)
                if not r["ok"]:
                    return {"ok": False, "failure": f"{st}: {r.get('failure')}"}
            w = HN.brew_wait(self.ep)
            if not w["ok"]:
                return {"ok": False, "failure": f"brew wait: {w}"}
            yield from self._get(agent, "handover_spot")
            r = self._stage(agent, "S3"); agent.release("outlet")
            return {"ok": r["ok"], "failure": r.get("failure"), "evidence": ["episode_log:S3"]}
        if t["kind"] == "tray_load":
            yield from self._get(agent, "tray")
            r = self._stage(agent, "S4"); agent.release("handover_spot")
            return {"ok": r["ok"], "failure": r.get("failure"), "evidence": ["episode_log:S4"]}
        return {"ok": False, "failure": f"xarm cannot do {t['kind']}"}


class G1Body:
    def __init__(self, *a, **k):
        raise NotImplementedError("G1 tray-carry controller is not ported to the coffee_lab team scene yet (TEAM_RUNNER_DESIGN.md 6.1-6.2)")


class Go2Body:
    def __init__(self, *a, **k):
        raise NotImplementedError("Go2 table-check component is not ported to the coffee_lab team scene yet (TEAM_RUNNER_DESIGN.md 6.1)")
