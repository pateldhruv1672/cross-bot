"""Run the body actuation contract (crossbot.agent.body_contract) against the body adapters that exist in this repo and
write an evidence JSON. Protocol conformance only: symbolic backends, no physics, no robot motion.

  python tools/arch/body_contract_report.py --out docs/evidence/body_contract_<stamp>.json
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from crossbot.agent.actuation import catalog_effects
from crossbot.agent.body_contract import CAPABILITIES, ContractCase, run_contract


class _LabBody:
    def __init__(self, lab, robot): self.lab, self.robot = lab, robot
    def observe(self): return self.lab.observe(self.robot)
    def execute(self, step): return self.lab.execute(self.robot, step)


def cases():
    from crossbot.bodies.symbolic import SymbolicLab
    from crossbot.tasks.executor import TaskRunner

    def lab_setup():
        lab = SymbolicLab()
        return lambda: _LabBody(lab, "xarm7_bimanual")
    yield ("SymbolicLab xarm7_bimanual (crossbot/bodies/symbolic.py)",
           ContractCase("xarm7_bimanual", lab_setup, {"action": "press", "target": "coffee_machine"},
                        lambda c: [("white_coffee_cup", "on", "coffee_machine")] if c.get("action") == "press" else [], backend="symbolic"))

    holder = {}
    def world_setup():
        holder["tr"] = TaskRunner("coffee_lab", use_agentcanvas=False)
        return lambda: _LabBody(holder["tr"].world, "xarm7_bimanual")   # same observe/execute the TaskRunner backend uses
    world_setup()
    yield ("SymbolicWorld coffee_lab xarm7_bimanual (crossbot/core/world.py, delta observe)",
           ContractCase("xarm7_bimanual", world_setup, {"action": "press", "target": "coffee_machine"},
                        catalog_effects(holder["tr"].catalog, "xarm7_bimanual"), backend="symbolic"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = []
    for label, c in cases():
        rep = run_contract(c)
        rows.append({"body": label, **rep})
        print(label, {k: v["passed"] for k, v in rep["results"].items()})
    doc = {"schema": "crossbot.body_contract_report/v1", "at": time.time(), "capabilities": list(CAPABILITIES),
           "note": "Protocol conformance of existing adapters (symbolic, no physics). A pass is not physical stop or task success; "
                   "no physics or real-robot adapter exists yet to test.", "bodies": rows}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(doc, open(a.out, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
