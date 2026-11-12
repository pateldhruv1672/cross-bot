"""Readiness requires a real crossbot.body_contract/v1 report bound to this robot and backend kind (review of #58 at
13f1451). Positive cases use a report produced by run_contract() on the symbolic Body fixture; negatives are
mutations of it. None of this is hardware validation."""
import copy, os, sys, time
import pytest
sys.path.insert(0, os.path.dirname(__file__))
from test_decentralized_runtime import contract_report                 # noqa: E402  real run_contract report
from crossbot.agent.body_contract import CAPABILITIES, SCHEMA
from crossbot.runtime.readiness import require_backend, BackendNotReady, REQUIRED

ROBOT = "xarm7_bimanual"


class Body:
    def __init__(self, contract): self.contract = contract
    def observe_full(self): return {}
    def safe_stop(self): return {"acknowledged": True, "quiescent": True}


def adapter(report=None, **over):
    c = {"backend": "symbolic_world_in_process", "backend_kind": "symbolic", "privileged": True,
         "body_contract": copy.deepcopy(report if report is not None else contract_report(ROBOT))}
    c.update(over)
    return Body(c)


def ok(b, mode="privileged_evaluation", robot=ROBOT):
    return require_backend(b, "takeover", robot, mode)


def test_required_names_are_exactly_the_body_contract_v1_capabilities():
    assert REQUIRED == frozenset(CAPABILITIES) and len(REQUIRED) == 5


def test_real_symbolic_report_for_this_robot_passes_only_in_privileged_evaluation():
    rep = contract_report(ROBOT)
    assert rep["schema"] == SCHEMA and rep["robot"] == ROBOT and rep["backend"] == "symbolic" and rep["takeover_ready"]
    assert ok(adapter())["backend_kind"] == "symbolic"
    with pytest.raises(BackendNotReady, match="privileged_evaluation"):
        ok(adapter(), mode="deployment")
    with pytest.raises(BackendNotReady, match="privileged_evaluation"):
        ok(adapter(privileged=False))


def test_bare_capability_names_are_not_evidence():
    with pytest.raises(BackendNotReady, match="not evidence"):
        ok(Body({"backend_kind": "symbolic", "privileged": True, "capabilities": list(CAPABILITIES)}))


def test_report_for_another_robot_is_refused():
    rep = copy.deepcopy(contract_report(ROBOT)); rep["robot"] = "some_other_robot"
    with pytest.raises(BackendNotReady, match="for robot"):
        ok(adapter(rep))
    with pytest.raises(BackendNotReady, match="for robot"):          # g1's own real report on the xarm runtime
        ok(adapter(contract_report("g1")))
    with pytest.raises(BackendNotReady, match="no robot id"):
        require_backend(adapter(), "takeover", None, "privileged_evaluation")


@pytest.mark.parametrize("kind,report_backend,why", [
    ("physics", "symbolic", "does not match"), ("symbolic", "physics", "does not match"), (None, "symbolic", "backend kind"),
    ("real", "real", "not authorized")])
def test_report_backend_must_match_adapter_kind_and_real_is_refused(kind, report_backend, why):
    rep = copy.deepcopy(contract_report(ROBOT)); rep["backend"] = report_backend
    with pytest.raises(BackendNotReady, match=why):
        ok(adapter(rep, backend_kind=kind))


@pytest.mark.parametrize("failed", sorted(REQUIRED))
def test_report_capability_not_passed_fails_closed(failed):
    rep = copy.deepcopy(contract_report(ROBOT)); rep["results"][failed]["passed"] = False
    with pytest.raises(BackendNotReady, match=failed):
        ok(adapter(rep))


def test_go2_real_report_does_not_pass_reconciliation():
    rep = contract_report("go2")                                   # go2 has only idempotent skills
    assert rep["results"]["ambiguous_outcome_reconciliation"]["passed"] is False
    with pytest.raises(BackendNotReady, match="ambiguous_outcome_reconciliation"):
        require_backend(adapter(rep), "takeover", "go2", "privileged_evaluation")


@pytest.mark.parametrize("change,why", [
    (lambda r: r.update(schema="crossbot.body_contract/v0"), "schema"),
    (lambda r: r.update(at=None), "valid time"), (lambda r: r.update(at=time.time() + 3600), "valid time"),
    (lambda r: r.update(at=time.time() - 30 * 24 * 3600), "old")])
def test_report_schema_and_time(change, why):
    rep = copy.deepcopy(contract_report(ROBOT)); change(rep)
    with pytest.raises(BackendNotReady, match=why):
        ok(adapter(rep))


def test_missing_contract_or_methods_fail_closed():
    with pytest.raises(BackendNotReady):
        require_backend(object(), "fallback", ROBOT, "privileged_evaluation")
    b = adapter(); b.safe_stop = None
    with pytest.raises(BackendNotReady, match="safe_stop"):
        ok(b)
