"""Crash-after-actuation takeover on the shared Neo4j EventLog (issue #12 follow-up). Protocol evidence, not physics.

Process A (local agent of arm A) claims a task, announces "actuation:<cmd> press machine", presses (the effect lands in
a world-state file standing in for the machine), and is SIGKILLed before it can write the outcome. After the lease ends
in DATABASE time, process B (arm B's local agent) claims, runs takeover_check against a fresh observation of the machine
and its own ActuatorGate, and must NOT press again; it completes with evidence instead.
    env -u PYTHONPATH .venv_crossbot/bin/python tools/arch/takeover_crash_demo.py
"""
from __future__ import annotations
import json, os, signal, subprocess, sys, tempfile, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

ARM_A = r"""
import json, os, sys, time
sys.path.insert(0, %(repo)r)
from crossbot.memory.store_neo4j import Neo4jStore
from crossbot.memory.events import EventLog
from crossbot.agent.actuation import ActuatorGate, Fence, ACTUATION_NOTE
log = EventLog(Neo4jStore.from_env(), %(ns)r)
tok = log.claim("brew_1", "arm_a", ["arm"], lease_s=4.0)["token"]
log.accept("brew_1", "arm_a", tok, {"preconditions_checked": [{"atom": "on(cup, spout)", "source": "demo"}]}, lease_s=4.0)
class FileMachine:
    def observe(self):
        s = json.load(open(%(state)r)); return {"facts": [{"subject": "machine", "predicate": "state", "obj": s["machine"]}]}
    def execute(self, step):
        s = json.load(open(%(state)r)); s["presses"] += 1; s["machine"] = "activated"; json.dump(s, open(%(state)r, "w")); os.sync()
        print("ACTUATED", flush=True); time.sleep(60); return {"success": True, "failure_reason": None, "facts": []}
gate = ActuatorGate("arm_a", FileMachine(), state_dir=%(dir_a)r, fence_provider=lambda: Fence(log, "brew_1", "arm_a", tok, lease_margin_s=0.5))
log.progress("brew_1", "arm_a", tok, note=ACTUATION_NOTE + "arm_a-cmd1 press machine", lease_s=4.0)
gate.execute({"action": "press", "target": "machine"})
"""


def main():
    from crossbot.memory.store_neo4j import Neo4jStore
    from crossbot.memory.events import EventLog
    from crossbot.agent.actuation import ActuatorGate, EffectVerifier, Fence, takeover_check, prior_actuation
    stamp = time.strftime("%Y%m%d_%H%M%S"); ns = f"demo_takeover_{stamp}"
    tmp = Path(tempfile.mkdtemp(prefix="takeover_"))
    state = tmp / "machine.json"; state.write_text(json.dumps({"machine": "idle", "presses": 0}))
    log = EventLog(Neo4jStore.from_env(), ns)
    log.offer("brew_1", "brew_cup", "xarm_cell", required_capabilities=["arm"], goal="press the brew button once")
    a = subprocess.Popen([sys.executable, "-c", ARM_A % {"repo": str(REPO), "ns": ns, "state": str(state), "dir_a": str(tmp / "a")}],
                         stdout=subprocess.PIPE, text=True)
    first = a.stdout.readline().strip()
    a.send_signal(signal.SIGKILL); a.wait(timeout=10)
    t_kill = time.time()
    # B waits for the lease to end in DB time, then claims
    while True:
        t = log.get("brew_1")
        if t["status"] == "offered":
            break
        time.sleep(0.5)
    tok_b = log.claim("brew_1", "arm_b", ["arm"], lease_s=30.0)["token"]
    class FileMachineB:
        presses = 0
        def observe(self):
            s = json.loads(state.read_text()); return {"facts": [{"subject": "machine", "predicate": "state", "obj": s["machine"]}]}
        def execute(self, step):
            s = json.loads(state.read_text()); s["presses"] += 1; s["machine"] = "activated"; state.write_text(json.dumps(s))
            return {"success": True, "failure_reason": None, "facts": []}
    body_b = FileMachineB()
    verifier = EffectVerifier(lambda c: [("machine", "state", "activated")] if c.get("action") == "press" else [], body_b.observe)
    hist = log.history("brew_1")
    tc = takeover_check(hist, verifier)
    gate_b = ActuatorGate("arm_b", body_b, state_dir=str(tmp / "b"), verifier=verifier,
                          fence_provider=lambda: Fence(log, "brew_1", "arm_b", tok_b, lease_margin_s=2.0))
    if tc["decision"] == "already_done":
        log.accept("brew_1", "arm_b", tok_b, {"takeover_check": tc})
        log.complete("brew_1", "arm_b", tok_b, outcome={"reconciled_from": tc["details"]}, evidence=[f"fresh_observation:machine.state=activated@{time.time():.3f}"])
        action = "completed without re-pressing"
    elif tc["decision"] == "proceed":
        log.accept("brew_1", "arm_b", tok_b, {"takeover_check": tc})
        r = gate_b.execute({"action": "press", "target": "machine"})
        log.complete("brew_1", "arm_b", tok_b, outcome={"pressed": r["success"]}, evidence=[r.get("cmd_id") or "x"])
        action = "pressed once"
    else:
        log.reject("brew_1", "arm_b", "previous actuation outcome unknown", token=tok_b)
        action = "rejected (outcome unknown)"
    rep = {"namespace": ns, "arm_a_first_line": first, "killed_at": t_kill, "takeover_check": tc, "arm_b_action": action,
           "presses": json.loads(state.read_text())["presses"], "final_task": log.get("brew_1"),
           "history": [{k: e.get(k) for k in ("seq", "kind", "producer", "status_after", "token", "reason")} for e in log.history("brew_1")]}
    out = REPO / "runs" / "arch" / f"takeover_crash_{stamp}.json"
    out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps({k: rep[k] for k in ("arm_a_first_line", "arm_b_action", "presses")}, indent=1))
    for h in rep["history"]:
        print("  ", h)
    print("->", out)


if __name__ == "__main__":
    main()
