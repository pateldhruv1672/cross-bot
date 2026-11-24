"""Regressions for the three defects the agentic e2e test found (docs/evidence/agentic_e2e_20261112/REPORT.md), fixed on
integration/thesis-system. Symbolic protocol fixtures and labelled fakes only (privileged symbolic evidence, not physics).

  A4  a refused takeover left the task offered with no robot able to take it, without notice (stranded)
  A2  the coffee cell accepted serve_coffee while the tray was at a guest table and failed after brewing
  C3  the runtime planned with RecentRetriever (k newest facts, query-blind) when no retriever was injected
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "tools" / "e2e"))
import test_decentralized_runtime as R                     # noqa: E402
import agentic_e2e as E                                    # noqa: E402
from crossbot.runtime.robot import RobotRuntime            # noqa: E402
from crossbot.retrieval.graphrag import GraphRAGRetriever  # noqa: E402


def _tray_offered(f):
    return next((t for t in f.log.tasks() if (t.get("payload") or {}).get("kind") == "deliver_tray"), None)


def _alerts(f, task_id):
    return [e for e in E.events(f) if e["kind"] == "operator_alert" and e.get("task_id") == task_id]


def _takeover_after_crash(tmp, crash_on):
    """g1 claims deliver_tray, sends one command, dies; the lease expires; a restarted g1 (fresh state) claims it."""
    f = E.make_fleet(tmp, robots=("xarm7_bimanual", "g1", "go2"))
    E.request(f, "serve_coffee", tag="a4")
    for _ in range(60):
        for r in ("xarm7_bimanual", "go2"):
            f.rts[r].tick()
        if _tray_offered(f) and _tray_offered(f)["status"] == "offered":
            break
    dt = _tray_offered(f)
    f.bodies["g1"].crash_after = crash_on
    try:
        for _ in range(10):
            f.rts["g1"].tick()
    except R.Crash:
        pass
    f.rts["g1"].actuator.close()
    f.clock.t += 10_000                                      # the store clock passes the lease
    calls_before = len(f.bodies["g1"].calls)
    g1b = RobotRuntime("g1", f.pack, f.log, f.canvas, f.bodies["g1"], state_dir=Path(tmp) / "fresh", retriever_factory=E.RecentRetriever,
                       claim_jitter_s=0, execution_mode="privileged_evaluation")
    g1b.start(); f.rts["g1"] = g1b
    for _ in range(5):
        g1b.tick()
    return f, dt["task_id"], f.bodies["g1"].calls[calls_before:]


def test_a4_refused_takeover_is_escalated_once_not_silently_stranded(tmp_path):
    f, tid, new_cmds = _takeover_after_crash(tmp_path, "pick")
    try:
        assert new_cmds == []                                            # still nothing replayed (unchanged safety)
        hist = [e["kind"] for e in f.log.history(tid)]
        assert "reject" in hist and f.log.get(tid)["status"] == "offered"
        alerts = _alerts(f, tid)
        assert len(alerts) == 1, alerts                                  # escalated exactly once, linked to the task
        p = alerts[0].get("payload") or {}
        assert p.get("kind") == "takeover_refused" and p.get("task") == tid and p.get("takeover_from") == "g1"
        assert [x["action"] for x in p.get("prior_actions", [])] == ["pick"]
        for _ in range(5):                                               # later refusals do not repeat the alert
            f.rts["g1"].tick()
        assert len(_alerts(f, tid)) == 1
    finally:
        E.close(f)


def test_a4_idempotent_prior_step_still_continues_without_alert(tmp_path):
    f, tid, _ = _takeover_after_crash(tmp_path, "navigate_to")
    try:
        assert _alerts(f, tid) == []
        assert f.log.get(tid)["status"] != "offered"                     # taken over (navigate_to is idempotent)
    finally:
        E.close(f)


def test_a2_cell_does_not_accept_serve_coffee_while_the_tray_is_away(tmp_path):
    f = E.make_fleet(tmp_path)
    try:
        E.request(f, "serve_coffee", tag="first")
        assert E.spin(f, lambda: any(e["kind"] == "delivered" for e in E.events(f)), n=120) is not None
        tray = f.canvas.g.current("tray", "on")
        assert tray is not None and tray.obj != "xarm_station"           # the tray is at the guest's table now
        xa, body = f.rts["xarm7_bimanual"], f.bodies["xarm7_bimanual"]
        n0 = len(body.calls)
        tid = E.request(f, "serve_coffee", {"cup": "mug_2", "person": "guest_2"}, tag="second")
        for _ in range(3):
            xa.tick()
        hist = f.log.history(tid)
        assert body.calls[n0:] == []                                     # nothing brewed / moved for the second coffee
        assert not any(e["kind"] in ("accept", "ack") for e in hist), [e["kind"] for e in hist]
        reasons = " ".join((e.get("reason") or "") for e in hist if e["kind"] in ("release", "reject"))
        assert "on(tray, xarm_station)" in reasons
    finally:
        E.close(f)


def test_a2_tray_preconditions_come_from_the_env_pack():
    from crossbot.core.envpack import load_envpack
    pre = load_envpack("coffee_lab").handovers["serve_coffee"].preconditions
    assert "on(tray, xarm_station)" in pre and "not held_by(tray, *)" in pre


def test_c3_runtime_default_retriever_is_graphrag_over_the_filtered_view(tmp_path):
    f = E.make_fleet(tmp_path, robots=("xarm7_bimanual",), mode="deployment", retriever=None)
    try:
        rt = f.rts["xarm7_bimanual"]
        assert isinstance(rt.agent.retriever, GraphRAGRetriever)
        assert rt.agent.memory_filter is rt.memory_filter is not None   # retrieval reads the deployment view
        g = rt.canvas.g
        g.add_entity("mug_9", "object", "blue mug 9"); g.add_entity("shelf_9", "fixture", "shelf 9")
        f9 = g.assert_fact("mug_9", "on", "shelf_9", f.clock.t - 50, observer="xarm7_bimanual", source="perception")
        for i in range(40):                                              # newer facts about other things
            g.add_entity(f"chair_{i}", "fixture", f"chair {i}")
            g.assert_fact(f"chair_{i}", "located_in", "seating_area", f.clock.t - 40 + i * 0.5, observer="go2", source="perception")
        out = rt.agent.retrieve({"goal": 'Do exactly: action "pick" with target "mug_9" and args {}.', "history": []})
        fid = f9.id if hasattr(f9, "id") else f9
        assert fid in [x["fact"] for x in out["facts"]]
    finally:
        E.close(f)
