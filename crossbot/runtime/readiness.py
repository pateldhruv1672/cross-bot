"""Runtime readiness: may this robot's adapter be trusted for takeover, code-as-policy fallback or restart reconciliation?
Not a replacement HAL, not proof of physical safety, and it authorizes no hardware motion.

A thin wrapper over the ONE shared checker in crossbot.agent.body_contract (session binding, #62):
  * evidence is a crossbot.body_contract/v1.1 report from run_contract(case, bind=<this adapter>) held in the adapter's
    declaration (contract['body_contract'] or the declaration itself). A declared capability list is NOT evidence;
    v1 and unbound reports are refused;
  * report_problem() binds it to THIS robot and the live ContractSession of the concrete adapter (instance, actuator
    session, code, checker, process; latest report of the session only; non-moving live probe in the report) and
    applies the backend policy: symbolic only for a privileged adapter in a privileged_evaluation runtime, physics
    accepted (simulation only), real ALWAYS refused. The adapter's declared backend_kind is passed only to RESTRICT the
    kind bound in its session (they must agree);
  * at FEATURE START (gate=the robot's ActuatorGate) feature_problem() additionally re-runs the non-moving live probe
    (fresh, advancing sensor-clock observations; idle stop acknowledged and quiescent) through the gate, never during
    an ongoing command. A failed refresh refuses the feature and revokes the report.
A passing check never authorizes hardware motion: that needs a separate per-run, bench-present user authorization.
"""
from collections.abc import Mapping

from ..agent.body_contract import (BACKEND_KINDS, CAPABILITIES, MAX_REPORT_AGE_S, SCHEMA, contract_session_of,
                                   feature_problem, probe_problem, report_problem)

REQUIRED = frozenset(CAPABILITIES)


class BackendNotReady(ValueError):
    pass


def contract_report(contract):
    """The adapter's body_contract report: the declaration itself when it is a report, else contract['body_contract']."""
    if not isinstance(contract, Mapping):
        return None
    if contract.get("schema") is not None:
        return contract
    rep = contract.get("body_contract")
    return rep if isinstance(rep, Mapping) else None


def require_backend(body, feature, robot=None, execution_mode="deployment", now=None, max_report_age_s=MAX_REPORT_AGE_S,
                    *, gate=None):
    """body: the CONCRETE adapter (runtime: GuardedBody.b). Without gate: the pure, repeatable report_problem() check
    (no actuator call). With gate (the robot's ActuatorGate commanding this adapter): feature start via
    feature_problem(), which also refreshes the non-moving live probe through the gate. Raises BackendNotReady."""
    def refuse(why):
        raise BackendNotReady(f"{feature} blocked: {why}")
    contract = getattr(body, "contract", None)
    if not isinstance(contract, Mapping):
        refuse("backend declares no contract")
    rep = contract_report(contract)
    if rep is None:
        refuse(f"no crossbot.body_contract report (run_contract(case, bind=adapter)); declared capability names are not evidence")
    if not robot:
        refuse("no robot id to bind the contract report to")
    kind = contract.get("backend_kind")
    if kind not in BACKEND_KINDS:
        refuse(f"adapter declares no backend kind ({', '.join(BACKEND_KINDS)})")
    kw = dict(execution_mode=execution_mode, privileged=contract.get("privileged") is True, max_age_s=max_report_age_s)
    if gate is not None:
        s = contract_session_of(body)
        if s is None:
            refuse("no genuine ContractSession on the concrete adapter (adapter-provided sessions are not accepted)")
        if contract_session_of(gate) is not s:
            refuse("the actuator gate does not command this adapter's contract session")
        why = feature_problem(rep, gate, robot, kind, now, **kw)
    else:
        why = report_problem(rep, body, robot, kind, now, **kw)
    if why:
        refuse(why)
    for method in ("observe_full", "safe_stop"):
        if not callable(getattr(body, method, None)):
            refuse(f"backend passed its contract but lacks {method}()")
    return dict(contract)


def session_dispatch_problem(body, gate, robot, execution_mode="deployment", now=None, max_report_age_s=MAX_REPORT_AGE_S):
    """Pure per-command check (no actuator call) for every step of a session-bound feature (takeover, restart
    reconciliation, fallback), evaluated by the ActuatorGate INSIDE its command lock right before dispatch: the shared
    report_problem() + probe_problem() (passing feature-start probe since the current report, 600 s window). None = ok."""
    contract = getattr(body, "contract", None)
    if not isinstance(contract, Mapping):
        return "backend declares no contract"
    kind = contract.get("backend_kind")
    if kind not in BACKEND_KINDS:
        return f"adapter declares no backend kind ({', '.join(BACKEND_KINDS)})"
    why = report_problem(contract_report(contract), gate, robot, kind, now, execution_mode=execution_mode,
                         privileged=contract.get("privileged") is True, max_age_s=max_report_age_s)
    return why or probe_problem(gate)
