"""Zero-rule report for team runs (Dhruv 2026-11-27 20:18: build the end-to-end system without rule-based checking or pack fallbacks).

report(predictor) lists every rule or fallback path the team runtime knows of and whether it is ENABLED for this run, read from
the same switches the teams use (the functions below are what the team code calls). tools/e2e/zero_rule_check.py refuses a launch
when any item is active; -AllowRules turns the run into a labelled diagnostic.

Run-specific executor switches come from the run directory's binding kwargs (g1_kwargs.json, go2_kwargs.json, xarm_kwargs.json)
when report() is given run_dir or the environment has CROSSBOT_RUN_DIR; otherwise the binding defaults are read from the code.
Simulator-state reads inside executors that have no switch are listed as active: they are not decisions of the team and
the team side cannot turn them off (owners in the fallback ledger cross-bot/state/parallelRun/agentTeams/fallbacks)."""
from __future__ import annotations

import inspect
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional


# ---------------- switches used by the team code (single source of truth) ----------------
def team_mode() -> str:
    """'team' (default) or 'baseline'; launch.py --mode sets CROSSBOT_TEAM_MODE for the robot processes."""
    return os.environ.get("CROSSBOT_TEAM_MODE", "team")


def predictor_name() -> str:
    """'model' (default: ModelOutcomePredictor) or 'rules-baseline' (declared-rule chaining, RQ2 baseline only)."""
    p = os.environ.get("CROSSBOT_PREDICTOR", "model")
    return p if p in ("model", "rules-baseline") else "model"


def pack_emits_enabled(mode: Optional[str] = None) -> bool:
    """F1: pack-declared follow-on offers after a completed task (PlannerAgent.finish)."""
    return (mode or team_mode()) == "baseline"


def pack_duties_enabled(mode: Optional[str] = None) -> bool:
    """F2: pack standing duties (Go2 survey duty) instead of the robot's planner deciding when to look."""
    return (mode or team_mode()) == "baseline" or os.environ.get("CROSSBOT_GO2_PACK_DUTY") == "1"


def seat_association_enabled(mode: Optional[str] = None) -> bool:
    """F6: identity of a named person by elimination from the layout (the one person seen at a remembered table)."""
    return (mode or team_mode()) == "baseline" or os.environ.get("CROSSBOT_GO2_SEAT_ASSOC") == "1"


def body_odometry(body: str, body_kwargs: Optional[dict] = None) -> Optional[str]:
    """Odometry mode the G1 body will run with, read from the code without importing it (Isaac modules do not import in
    preflight): body_kwargs['odometry'] if given; else the body class's own __init__ default for 'odometry', or the value
    it passes to super().__init__(odometry=...) (CafeG1BodyR6 always passes 'leg'), following base classes in the same file.
    None when the class cannot be found."""
    if (body_kwargs or {}).get("odometry"):
        return str(body_kwargs["odometry"])
    if not body or ":" not in body:
        return None
    import ast
    mod, cls = body.split(":", 1)
    path = Path(__file__).resolve().parents[4] / (mod.replace(".", "/") + ".py")
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}

    def lit(v):
        return v.value if isinstance(v, ast.Constant) and isinstance(v.value, str) else None

    def find(name, depth=0):
        c = classes.get(name)
        if c is None or depth > 6:
            return None
        init = next((f for f in c.body if isinstance(f, ast.FunctionDef) and f.name == "__init__"), None)
        if init is not None:
            for call in ast.walk(init):                      # super().__init__(..., odometry="leg")
                if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr == "__init__":
                    for kw in call.keywords:
                        if kw.arg == "odometry" and lit(kw.value):
                            return lit(kw.value)
            args = init.args.args + init.args.kwonlyargs
            defaults = [None] * (len(init.args.args) - len(init.args.defaults)) + list(init.args.defaults) + list(init.args.kw_defaults)
            for a, d in zip(args, defaults):
                if a.arg == "odometry" and d is not None and lit(d):
                    return lit(d)
        for b in c.bases:
            nm = b.id if isinstance(b, ast.Name) else getattr(b, "attr", None)
            r = find(nm, depth + 1) if nm else None
            if r:
                return r
        return None
    return find(cls)


# ---------------- report ----------------
def _kwargs(run_dir: Optional[str], name: str) -> Optional[dict]:
    if not run_dir:
        return None
    p = Path(run_dir) / f"{name}_kwargs.json"
    try:
        return json.loads(p.read_text(encoding="utf-8-sig")) if p.exists() else None
    except Exception:
        return None


def _default(fn_path: str, arg: str, fallback: Any) -> Any:
    try:
        mod, fn = fn_path.split(":")
        import importlib
        sig = inspect.signature(getattr(importlib.import_module(mod), fn))
        d = sig.parameters[arg].default
        return fallback if d is inspect.Parameter.empty else d
    except Exception:
        return fallback


def report(predictor: str = "model", run_dir: Optional[str] = None) -> Dict[str, Any]:
    run_dir = run_dir or os.environ.get("CROSSBOT_RUN_DIR")
    mode = team_mode()
    items: List[Dict[str, Any]] = []

    def add(fid, name, active, detail, owner="core"):
        items.append({"id": fid, "name": name, "active": bool(active), "detail": detail, "owner": owner})

    add("MODE", "team_mode", mode != "team", f"team runtime mode {mode!r} (baseline turns on the labelled pack fallbacks)")
    add("F1", "pack_emits", pack_emits_enabled(mode), "pack follow-on offers: off; the planner decides follow-ons (PlannerAgent.follow_ons)"
        if not pack_emits_enabled(mode) else "pack emits on (baseline)")
    add("F2", "pack_duties", pack_duties_enabled(mode), "Go2 planner decides when and where to survey; pack duties not read"
        if not pack_duties_enabled(mode) else "pack standing duty on (baseline or CROSSBOT_GO2_PACK_DUTY=1)", "go2Team")
    add("F6", "layout_elimination_identity", seat_association_enabled(mode),
        "guest identity only from perceived attributes and positions (SAM 3 + Cosmos + depth); no seat association"
        if not seat_association_enabled(mode) else "seat association on (baseline or CROSSBOT_GO2_SEAT_ASSOC=1)", "go2Team")
    add("PREDICTOR", "outcome_predictor", predictor != "model",
        "ModelOutcomePredictor (Cosmos-Reason2-8B on the robot's own frame + shared memory + body feasibility hooks)"
        if predictor == "model" else f"{predictor!r}: declared-rule chaining (RQ2 baseline)")
    add("RULE-CHECK", "rule_precondition_check", predictor != "model",
        "no declared-rule precondition or effect checking in the active path" if predictor == "model" else "declared rules checked (baseline)")
    # G1 executor switches
    g1k = _kwargs(run_dir, "g1") or {}
    rf = g1k.get("route_fallback", _default("crossbot.agents.team.core.cafe_bindings:g1", "route_fallback", "off"))
    add("F10", "executor_invented_routes", rf != "off", f"G1 route_fallback={rf!r}; team G1 Navigation always passes params.route",
        "g1Executor + g1Team")
    bk = dict(g1k.get("body_kwargs") or {})
    body = g1k.get("body") or ""
    odo = body_odometry(body, bk)
    add("G1-S3", "g1_pose_from_simulator", odo != "leg",
        f"G1 body {body or '(none in run kwargs)'} odometry={odo!r} (from body_kwargs, else the body class: 'leg' = own encoders + IMU; "
        f"'sim' = pelvis root pose)", "g1Executor")
    for fid, what in (("G1-S1", "destination counter pose from the authored scene and tray-in-torso from simulator state (place)"),
                      ("G1-S2", "tray clearance above the counter from simulator state (lift trim)"),
                      ("G1-S4", "tray pose from simulator state when tray perception has no estimate (pick)"),
                      ("G1-S5", "tray speed from simulator state (tray-at-rest check)"),
                      ("G1-S6", "cups on the tray and their masses from the simulator (payload model)")):
        add(fid, "g1_simulator_read", True, what + "; executor-internal, no switch on the team side (listed in each result)", "g1Executor")
    # Go2 executor switches
    gk = _kwargs(run_dir, "go2") or {}
    go2_odo, go2_obs = gk.get("odometry", "sim"), gk.get("policy_obs", "sim")
    add("F7", "go2_pose_from_simulator", go2_odo != "leg", f"Go2 odometry={go2_odo!r}", "go2Team")
    add("GO2-OBS", "go2_policy_obs_from_simulator", go2_obs != "imu", f"Go2 policy_obs={go2_obs!r}", "go2Team")
    if gk and not gk.get("lidar"):
        add("GO2-LIDAR", "go2_without_lidar", True, "Go2 lidar=false: no live range guard and no L1 re-anchoring", "go2Team")
    # xArm executor
    add("F11", "xarm_simulator_read", True, "xArm primitives may still read simulator cup/machine state (ledger F11, partially addressed); "
        "executor-internal, listed in each result", "xarmPrimitives")
    return {"ok": not any(i["active"] for i in items), "mode": mode, "predictor": predictor, "run_dir": run_dir, "items": items}


if __name__ == "__main__":
    import sys
    print(json.dumps(report(sys.argv[1] if len(sys.argv) > 1 else predictor_name(), sys.argv[2] if len(sys.argv) > 2 else None), indent=1))
