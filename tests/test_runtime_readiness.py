import pytest
from crossbot.runtime.readiness import require_backend, BackendNotReady, REQUIRED

class Body:
    contract = {"backend": "protocol_fixture", "privileged": True, "capabilities": sorted(REQUIRED)}
    def observe_full(self): return {}
    def safe_stop(self): return True

@pytest.mark.parametrize("missing", sorted(REQUIRED))
def test_each_capability_is_required(missing):
    b = Body()
    b.contract = {**b.contract, "capabilities": sorted(REQUIRED - {missing})}
    with pytest.raises(BackendNotReady, match=missing): require_backend(b, "takeover")

@pytest.mark.parametrize("caps", [None, True, "safe_stop_ack", [True], {}])
def test_invalid_capability_declarations_fail_closed(caps):
    b = Body(); b.contract = {"capabilities": caps}
    with pytest.raises(BackendNotReady): require_backend(b, "fallback")

def test_missing_contract_fails_closed():
    with pytest.raises(BackendNotReady): require_backend(object(), "fallback")

def test_declared_but_missing_method_fails_closed():
    b = Body(); b.safe_stop = None
    with pytest.raises(BackendNotReady, match="safe_stop"): require_backend(b, "fallback")

def test_complete_declaration_passes_readiness_not_hardware_validation():
    assert require_backend(Body(), "fallback")["backend"] == "protocol_fixture"


def test_required_names_are_exactly_the_body_contract_v1_capabilities():
    from crossbot.agent.body_contract import CAPABILITIES
    assert REQUIRED == frozenset(CAPABILITIES) and len(REQUIRED) == 5


def _report(failed=()):
    from crossbot.agent.body_contract import CAPABILITIES, SCHEMA
    res = {k: {"passed": k not in failed, "detail": "fixture"} for k in CAPABILITIES}
    return {"schema": SCHEMA, "robot": "g1", "backend": "symbolic", "results": res,
            "capabilities": list(CAPABILITIES),                  # listed even when failed: results decide
            "takeover_ready": not failed}


def test_body_contract_report_with_all_results_passed_is_ready():
    b = Body(); b.contract = _report()
    assert require_backend(b, "takeover")["backend"] == "symbolic"


@pytest.mark.parametrize("failed", sorted(REQUIRED))
def test_body_contract_report_capability_listed_but_not_passed_fails_closed(failed):
    b = Body(); b.contract = _report(failed=(failed,))
    with pytest.raises(BackendNotReady, match=failed): require_backend(b, "takeover")


def test_unknown_contract_schema_fails_closed():
    b = Body(); b.contract = {**_report(), "schema": "crossbot.body_contract/v0"}
    with pytest.raises(BackendNotReady): require_backend(b, "takeover")
