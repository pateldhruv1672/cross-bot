"""Runtime readiness assertions, not a replacement HAL or proof of physical safety.
The required capabilities are exactly crossbot.agent.body_contract.CAPABILITIES (schema crossbot.body_contract/v1, PR #57);
this module never defines its own names. A backend's `contract` is either
  * a crossbot.body_contract/v1 report from run_contract(case): every capability must have PASSED in report["results"]
    (missing_capabilities); a capability listed but not passed does not count; or
  * a declaration {"capabilities": [...]} made by an adapter only after its contract tests passed (self-declared flags are
    necessary, not evidence; a v1 report is preferred).
Missing or malformed declarations fail closed. Passing proves protocol conformance on the backend that ran it, not
physical stop or task success, and authorizes no hardware motion.
"""
from collections.abc import Mapping

from ..agent.body_contract import CAPABILITIES, SCHEMA, missing_capabilities

REQUIRED = frozenset(CAPABILITIES)

class BackendNotReady(ValueError):
    pass

def require_backend(body, feature):
    contract = getattr(body, "contract", None)
    if isinstance(contract, Mapping) and contract.get("schema") == SCHEMA:
        missing = sorted(missing_capabilities(dict(contract)))
    elif isinstance(contract, Mapping) and contract.get("schema") is not None:
        missing = sorted(REQUIRED)                      # an unknown/other schema is not this contract
    else:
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
