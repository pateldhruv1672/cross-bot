"""Runtime readiness assertions, not a replacement HAL or proof of physical safety.
Adapters declare capabilities only after their contract tests pass. Missing declarations fail closed.
"""
from collections.abc import Mapping

REQUIRED = frozenset({"single_actuator_owner", "safe_stop_ack", "session_fencing", "observe_full",
                      "ambiguous_outcome_reconciliation"})   # same names as crossbot.body_contract/v1 (PR #57)

class BackendNotReady(ValueError):
    pass

def require_backend(body, feature):
    contract = getattr(body, "contract", None)
    caps = contract.get("capabilities", []) if isinstance(contract, Mapping) else []
    if not isinstance(caps, (list, tuple, set, frozenset)) or not all(isinstance(c, str) for c in caps):
        caps = []
    missing = sorted(REQUIRED - set(caps))
    if missing:
        raise BackendNotReady(f"{feature} blocked: backend lacks tested capabilities: {', '.join(missing)}")
    for method in ("observe_full", "safe_stop"):
        if not callable(getattr(body, method, None)):
            raise BackendNotReady(f"{feature} blocked: backend declares capabilities but lacks {method}()")
    return dict(contract)
