"""Runtime readiness: may this robot's adapter be trusted for takeover, code-as-policy fallback or restart reconciliation?
Not a replacement HAL, not proof of physical safety, and it authorizes no hardware motion.

Evidence is a crossbot.body_contract/v1 REPORT produced by crossbot.agent.body_contract.run_contract() against the
adapter (PR #57). A list of capability names declared by the adapter is NOT evidence and is refused. The report must
  * have schema crossbot.body_contract/v1 and every one of body_contract.CAPABILITIES PASSED (missing_capabilities);
  * be for THIS robot (report.robot == the runtime's robot id);
  * be for THIS adapter's backend kind: report.backend == contract['backend_kind'] (symbolic | physics | real);
  * be recent: a finite report.at, not in the future, at most max_report_age_s old.
Backend policy, decided explicitly:
  * symbolic: accepted ONLY in a privileged_evaluation runtime with a privileged adapter (labelled protocol tests);
    a symbolic report never enables takeover/fallback/reconciliation in deployment;
  * physics (simulated physics adapter): accepted;
  * real: refused here; hardware takeover/fallback needs separate per-run authorization and is not enabled.
Session binding: body_contract/v1 reports carry no adapter-instance or session field, so a report cannot yet be bound to
the actuator session that is running; recency is the only time binding available. Binding to the session needs a
schema change in crossbot.agent.body_contract (owner: agent_safety) and is an open item.
"""
import math, time
from collections.abc import Mapping

from ..agent.body_contract import CAPABILITIES, SCHEMA, missing_capabilities

REQUIRED = frozenset(CAPABILITIES)
BACKEND_KINDS = ("symbolic", "physics", "real")
MAX_REPORT_AGE_S = 7 * 24 * 3600.0


class BackendNotReady(ValueError):
    pass


def contract_report(contract):
    """The adapter's body_contract/v1 report: the declaration itself when it is a report, else contract['body_contract']."""
    if not isinstance(contract, Mapping):
        return None
    if contract.get("schema") is not None:
        return contract
    rep = contract.get("body_contract")
    return rep if isinstance(rep, Mapping) else None


def require_backend(body, feature, robot=None, execution_mode="deployment", now=None, max_report_age_s=MAX_REPORT_AGE_S):
    def refuse(why):
        raise BackendNotReady(f"{feature} blocked: {why}")
    contract = getattr(body, "contract", None)
    if not isinstance(contract, Mapping):
        refuse("backend declares no contract")
    rep = contract_report(contract)
    if rep is None:
        refuse("no crossbot.body_contract/v1 report (run_contract); declared capability names are not evidence")
    if rep.get("schema") != SCHEMA:
        refuse(f"contract report schema {rep.get('schema')!r} is not {SCHEMA}")
    missing = sorted(missing_capabilities(dict(rep)))
    if missing:
        refuse("backend lacks tested capabilities: " + ", ".join(missing))
    if not robot:
        refuse("no robot id to bind the contract report to")
    if rep.get("robot") != robot:
        refuse(f"contract report is for robot {rep.get('robot')!r}, not {robot!r}")
    kind = contract.get("backend_kind")
    if kind not in BACKEND_KINDS:
        refuse(f"adapter declares no backend kind ({', '.join(BACKEND_KINDS)})")
    if rep.get("backend") != kind:
        refuse(f"contract report backend {rep.get('backend')!r} does not match the adapter's backend kind {kind!r}")
    if kind == "symbolic" and not (execution_mode == "privileged_evaluation" and contract.get("privileged") is True):
        refuse("a symbolic contract report is accepted only for a privileged adapter in a privileged_evaluation runtime")
    if kind == "real":
        refuse("hardware takeover/fallback/reconciliation is not authorized in this runtime")
    try:
        at = float(rep.get("at"))
    except (TypeError, ValueError):
        at = float("nan")
    t = time.time() if now is None else float(now)
    if not math.isfinite(at) or at > t + 60.0:
        refuse("contract report has no valid time")
    if t - at > max_report_age_s:
        refuse(f"contract report is {(t - at) / 3600:.1f} h old (> {max_report_age_s / 3600:.0f} h)")
    for method in ("observe_full", "safe_stop"):
        if not callable(getattr(body, method, None)):
            refuse(f"backend passed its contract but lacks {method}()")
    return dict(contract)
