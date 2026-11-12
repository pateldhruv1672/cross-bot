"""Readiness is a thin wrapper over the shared body_contract.report_problem / feature_problem (#62 session binding,
migration of #58). Evidence is a crossbot.body_contract/v1.1 report bound to the LIVE adapter's ContractSession
(run_contract(case, bind=adapter)); negatives are mutations or misbindings of it. Protocol fakes only: none of this is
physics or hardware validation, and no report authorizes hardware motion."""
import copy, json, os, sys, time
import pytest
sys.path.insert(0, os.path.dirname(__file__))
from test_decentralized_runtime import Body, bind_report, contract_case, new_world      # noqa: E402
from crossbot.agent.actuation import ActuatorGate
from crossbot.agent.body_contract import (CAPABILITIES, SCHEMA, SCHEMA_V1, ContractSession, UndeclaredInstance,
                                          report_id_of, run_contract)
from crossbot.runtime.readiness import require_backend, BackendNotReady, REQUIRED

ROBOT = "xarm7_bimanual"


def live(robot=ROBOT, **over):
    b = Body(new_world(), robot)
    b.contract = {**Body.contract, **over}
    b.contract["body_contract"] = bind_report(b)
    return b


def ok(b, mode="privileged_evaluation", robot=ROBOT, **kw):
    return require_backend(b, "takeover", robot, mode, **kw)


def rehash(r):
    r["report_id"] = report_id_of(r)
    return r


def test_required_names_are_exactly_the_body_contract_capabilities():
    assert REQUIRED == frozenset(CAPABILITIES) and len(REQUIRED) == 5


def test_bound_symbolic_report_passes_only_in_privileged_evaluation():
    b = live()
    rep = b.contract["body_contract"]
    assert rep["schema"] == SCHEMA and rep["robot"] == ROBOT and rep["backend"] == "symbolic" and rep["takeover_ready"]
    assert rep["live_probe"]["passed"] and b.calls == []
    assert ok(b)["backend_kind"] == "symbolic"
    with pytest.raises(BackendNotReady, match="privileged_evaluation"):
        ok(b, mode="deployment")
    b.contract["privileged"] = False
    with pytest.raises(BackendNotReady, match="privileged_evaluation"):
        ok(b)


def test_bare_capability_names_are_not_evidence():
    b = Body(new_world(), ROBOT)
    b.contract = {"backend_kind": "symbolic", "privileged": True, "capabilities": list(CAPABILITIES)}
    with pytest.raises(BackendNotReady, match="not evidence"):
        ok(b)


def test_report_for_another_robot_or_no_robot_is_refused():
    b = live()
    with pytest.raises(BackendNotReady, match="for robot"):
        ok(b, robot="g1")
    g1 = live("g1")
    b.contract["body_contract"] = g1.contract["body_contract"]        # g1's own bound report on the xarm adapter
    with pytest.raises(BackendNotReady, match="for robot"):
        ok(b)
    with pytest.raises(BackendNotReady, match="no robot id"):
        require_backend(live(), "takeover", None, "privileged_evaluation")


@pytest.mark.parametrize("change,why", [
    (lambda c: c.update(backend_kind="physics"), "declares backend 'physics' but its contract session is 'symbolic'"),
    (lambda c: c.update(backend_kind=None), "backend kind"),
    (lambda c: c["body_contract"].update(backend="physics"), "does not match the live session backend"),
    (lambda c: c.update(backend_kind="real"), "declares backend 'real'"),
])
def test_declared_kind_only_restricts_the_session_kind(change, why):
    b = live(); change(b.contract)
    with pytest.raises(BackendNotReady, match=why):
        ok(b)


class RealBody(Body):
    BACKEND_KIND = "real"


def test_real_session_is_refused_even_with_a_valid_bound_report():
    b = RealBody(new_world(), ROBOT)                                   # in-process fake, nothing physical moves
    b.contract = {**Body.contract, "backend_kind": "real"}
    with pytest.raises(Exception):                                     # never driven or probed without authorization
        bind_report(b)
    assert b.calls == [] and b.stop_log == []
    b.contract["body_contract"] = bind_report(b, allow_motion=True)
    assert b.contract["body_contract"]["live_probe"]["passed"]
    with pytest.raises(BackendNotReady, match="real-backend execution is not authorized"):
        ok(b)


@pytest.mark.parametrize("failed", sorted(REQUIRED))
def test_report_capability_not_passed_fails_closed(failed):
    b = live(); b.contract["body_contract"]["results"][failed]["passed"] = False
    with pytest.raises(BackendNotReady, match=failed):
        ok(b)


def test_go2_report_does_not_pass_reconciliation():
    b = live("go2")
    assert b.contract["body_contract"]["results"]["ambiguous_outcome_reconciliation"]["passed"] is False
    with pytest.raises(BackendNotReady, match="ambiguous_outcome_reconciliation"):
        require_backend(b, "takeover", "go2", "privileged_evaluation")


@pytest.mark.parametrize("change,why", [
    (lambda r: r.update(schema="crossbot.body_contract/v0"), "schema"),
    (lambda r: r.update(schema=SCHEMA_V1), "no session binding"),
    (lambda r: r.update(at=None), "no valid time"),
    (lambda r: rehash(r.update(at=time.time() + 3600) or r), "future"),
    (lambda r: rehash(r.update(at=time.time() - 9 * 3600) or r), "predates the live session"),
    (lambda r: r["results"]["observe_full"].update(detail="edited"), "tampered")])
def test_report_schema_time_and_integrity(change, why):
    b = live(); change(b.contract["body_contract"])
    with pytest.raises(BackendNotReady, match=why):
        ok(b)


def test_report_age_cap_is_enforced():
    b = live()
    with pytest.raises(BackendNotReady, match="h old"):
        require_backend(b, "takeover", ROBOT, "privileged_evaluation", now=time.time() + 9 * 3600)


def test_missing_contract_or_methods_fail_closed():
    with pytest.raises(BackendNotReady):
        require_backend(object(), "fallback", ROBOT, "privileged_evaluation")
    b = live(); b.observe_full = None                                  # instance override: also replaced in memory
    with pytest.raises(BackendNotReady):
        ok(b)


def test_feature_start_goes_through_the_gate_commanding_this_adapter(tmp_path):
    b = live(); other = live()
    g = ActuatorGate(ROBOT, b, state_dir=str(tmp_path / "a"))
    try:
        stops = len(b.stop_log)
        assert ok(b, gate=g)["backend_kind"] == "symbolic" and len(b.stop_log) == stops + 1 and b.calls == []
        with pytest.raises(BackendNotReady, match="does not command this adapter"):
            ok(other, gate=g)
        b.stop_broken = True                                           # controller stops acknowledging after the report
        with pytest.raises(BackendNotReady, match="feature-start live probe failed"):
            ok(b, gate=g)
        b.stop_broken = False
        with pytest.raises(BackendNotReady, match="not the current report"):
            ok(b)                                                      # the failed refresh revoked it
    finally:
        g.close()
