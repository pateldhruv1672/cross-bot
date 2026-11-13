"""Durable LangGraph agent checkpoints (#11): retry / escalation state survives a real process restart.
Symbolic lab only; nothing is enabled, no hardware."""
import json, os, subprocess, sys, textwrap
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pytest

pytest.importorskip("langgraph.checkpoint.sqlite")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

CHILD = textwrap.dedent(r"""
    import json, os, sys
    sys.path.insert(0, sys.argv[1])
    from crossbot.agent.graph import RobotAgent, open_checkpointer
    from crossbot.bodies.symbolic import SymbolicLab
    from crossbot.memory.canvas import SharedCanvas
    from crossbot.robots.manifests import MANIFESTS
    from crossbot.vlm import ScriptedVLM
    db, crash_at = sys.argv[2], int(sys.argv[3])
    lab = SymbolicLab()
    class Body:
        n = 0
        def observe(self): return lab.observe("g1")
        def execute(self, step):
            Body.n += 1
            if Body.n == crash_at:
                os._exit(17)                       # the process dies while `act` is in flight
            return lab.execute("g1", step)
    llm = ScriptedVLM({"plan": lambda prompt, images: {"plan": [{"action": "carry_tray", "target": "serving_tray"}], "ledger_updates": []}})
    clock = iter(1.7e9 + i for i in range(100000)).__next__
    cp = open_checkpointer(db) if db != "-" else None
    a = RobotAgent(MANIFESTS["g1"], Body(), SharedCanvas(), llm, analyze_with_vlm=False, clock=clock, checkpointer=cp)
    out = a.run("carry the tray", task_id="t1", max_steps=12)
    print(json.dumps({"executed": Body.n, "outcome": out["outcome"], "step": out.get("step"),
                      "suppressed": [bool(h.get("suppressed")) for h in out.get("history", [])],
                      "resume": a.last_resume}))
""")


def _run(tmp_path, db, crash_at):
    script = tmp_path / "child.py"
    script.write_text(CHILD)
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    p = subprocess.run([sys.executable, str(script), ROOT, str(db), str(crash_at)], capture_output=True, text=True, timeout=300, env=env)
    return p.returncode, (json.loads(p.stdout.strip().splitlines()[-1]) if p.returncode == 0 else p.stderr[-2000:])


def test_retry_and_escalation_state_survive_a_real_process_restart(tmp_path):
    db = tmp_path / "g1" / "agent_checkpoints.sqlite"
    # process 1: first carry fails (tray not within reach), the process dies during the second carry (act in flight)
    rc, _ = _run(tmp_path, db, crash_at=2)
    assert rc == 17 and db.exists()
    # process 2 (new OS process, same SQLite file): the failure from process 1 still counts, so only ONE more attempt
    # executes before suppression and escalation; the in-flight act of process 1 is not replayed outside the guard
    rc, out = _run(tmp_path, db, crash_at=0)
    assert rc == 0, out
    assert out["resume"] and out["resume"]["thread_id"].startswith("g1|t1|") and not out["resume"]["escalated"]
    assert out["outcome"] == "escalated" and out["executed"] == 1
    assert out["suppressed"] == [False, False, True, True]       # history spans both processes: 2 failures, 2 suppressions
    # control without a checkpoint: a fresh process allows two failing attempts again
    rc, ctl = _run(tmp_path, "-", crash_at=0)
    assert rc == 0 and ctl["executed"] == 2 and ctl["outcome"] == "escalated"
    # process 3: the escalated thread stays escalated and executes nothing
    rc, out3 = _run(tmp_path, db, crash_at=0)
    assert rc == 0 and out3["executed"] == 0 and out3["outcome"] == "escalated" and out3["resume"]["escalated"]


def test_without_checkpointer_behaviour_is_unchanged_and_threads_are_isolated(tmp_path):
    from crossbot.agent.graph import RobotAgent, open_checkpointer
    from crossbot.bodies.symbolic import SymbolicLab
    from crossbot.memory.canvas import SharedCanvas
    from crossbot.robots.manifests import MANIFESTS
    from crossbot.vlm import ScriptedVLM
    plan = lambda prompt, images: {"plan": [{"action": "carry_tray", "target": "serving_tray"}], "ledger_updates": []}
    cp = open_checkpointer(tmp_path / "cp.sqlite")
    runs = []
    for tid in ("A", "B", None):
        lab = SymbolicLab(); n = {"x": 0}

        class B:
            def observe(self): return lab.observe("g1")
            def execute(self, step): n["x"] += 1; return lab.execute("g1", step)
        clock = iter(1.7e9 + i for i in range(100000)).__next__
        a = RobotAgent(MANIFESTS["g1"], B(), SharedCanvas(), ScriptedVLM({"plan": plan}), analyze_with_vlm=False, clock=clock,
                       checkpointer=cp if tid else None)
        out = a.run("carry the tray", task_id=tid, max_steps=12)
        runs.append((n["x"], out["outcome"], a.last_resume))
    assert runs[0][:2] == runs[1][:2] == runs[2][:2] == (2, "escalated")     # separate threads start fresh
    assert runs[0][2] is None and runs[1][2] is None


from test_decentralized_runtime import fleet, request, spin          # noqa: E402  (shared protocol fixture)


def test_runtime_opens_a_robot_local_checkpointer_and_threads_are_per_attempt(fleet, tmp_path):
    f = fleet(robots=("xarm7_bimanual",))
    xa = f.rts["xarm7_bimanual"]
    assert xa.checkpointer is not None and xa.agent.checkpointer is xa.checkpointer
    assert (tmp_path / "xarm7_bimanual" / "agent_checkpoints.sqlite").exists()
    tid = request(f)
    assert spin(f, lambda: f.log.get(tid)["status"] == "completed", n=40)
    threads = {r[0] for r in xa.checkpointer.conn.execute("SELECT DISTINCT thread_id FROM checkpoints")}
    assert threads and all(t.startswith(f"xarm7_bimanual|{tid}|") and t.endswith("|pinned") for t in threads)
    assert len({t.split("|")[3] for t in threads}) == len(threads)              # one thread per step attempt
