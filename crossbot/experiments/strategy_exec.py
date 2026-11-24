"""Strategy experiments S12 -> E9 (code-agent executive vs fixed primitives, graph diff, KDLoop budget) and
S13 -> E4 (per-stage failure attribution across robots). docs/strategies/S12.md, S13.md and their _PREREG.md files.

EVIDENCE CLASS: privileged symbolic world (crossbot.core.world.SymbolicWorld) driven by the REAL per-robot runtime
(RobotRuntime / ExecutiveRuntime, ActuatorGate, in-memory EventLog, shared canvas). E9 code-agent conditions call the
real Qwen model on the Spark vLLM. Nothing here is physics, Isaac or hardware evidence.

  python -m crossbot.experiments.strategy_exec e4 --out docs/results/strategies/raw/S13
  python -m crossbot.experiments.strategy_exec e9 --split dev|heldout --conditions fixed_primitives,code_agent,... --out ...
  python -m crossbot.experiments.strategy_exec graphdiff --out ...
"""
from __future__ import annotations
import argparse, hashlib, inspect, json, os, platform, subprocess, sys, tempfile, time, traceback
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from ..core.envpack import HandoverKind, load_envpack
from .symbolic_fleet import LABEL, build_fleet

ROBOTS = ("go2", "g1", "xarm7_bimanual")
TERM = ("completed", "failed", "rejected", "expired", "cancelled")


def git_rev() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[2], text=True).strip()
    except Exception:
        return "unknown"


# =================================================================== E9 / S12
def _kind(desc, params, required, prefer, success, recipe=(), pre=(), lease_s=180.0):
    return {"description": desc, "params": {p: {"type": "entity"} for p in params}, "required_skills": list(required),
            "prefer": list(prefer), "success": list(success), "preconditions": list(pre), "lease_s": lease_s,
            "recipe": [{"skill": s, "params": p} for s, p in recipe], "external": True}


# Novel task kinds: goal only. `oracle` = the recipe a person would have to AUTHOR for the fixed-primitive executive
# (condition fixed_authored); it is never shown to the code agent. Authored before any held-out run (S12_PREREG.md).
NOVEL = {
    # ---- dev split (prompt development allowed)
    "dev_cup_to_handover": dict(robot="xarm7_bimanual", split="dev", spec=_kind(
        "Put the cup on the cup handover spot of the station table.", ["cup"], ["pick", "place"], ["fixed_manipulator"],
        ["on($cup, handover_spot)"], pre=["not held_by($cup, *)"]),
        oracle=[("pick", {"object": "$cup"}), ("place", {"object": "$cup", "target": "handover_spot"})],
        episodes=[{"cup": "mug_2"}, {"cup": "mug_3"}, {"cup": "mug_1"}]),
    "dev_open_door": dict(robot="g1", split="dev", spec=_kind(
        "Open the door.", ["door"], ["navigate_to", "open_door"], ["humanoid"], ["door_state($door, open)"]),
        oracle=[("navigate_to", {"target": "$door"}), ("open_door", {"door": "$door"})],
        episodes=[{"door": "storage_door"}, {"door": "side_door"}, {"door": "storage_door"}]),
    "dev_survey": dict(robot="go2", split="dev", spec=_kind(
        "Look around the area and record what is there.", ["area"], ["survey"], ["quadruped"], ["inspected_by($area, *)"]),
        oracle=[("survey", {"targets": ["$area"]})],
        episodes=[{"area": "kitchenette"}, {"area": "work_desk"}, {"area": "kitchenette"}]),
    # ---- held-out split (never run before S12_PREREG.md is committed; no prompt change afterwards)
    "brew_to_handover": dict(robot="xarm7_bimanual", split="heldout", spec=_kind(
        "Make a coffee in the cup and leave it on the cup handover spot.", ["cup"], ["pick", "place", "press"], ["fixed_manipulator"],
        ["contents($cup, coffee)", "on($cup, handover_spot)"], pre=["not held_by($cup, *)"]),
        oracle=[("pick", {"object": "$cup"}), ("place", {"object": "$cup", "target": "coffee_machine"}), ("press", {"device": "coffee_machine"}),
                ("pick", {"object": "$cup"}), ("place", {"object": "$cup", "target": "handover_spot"})],
        episodes=[{"cup": "mug_1"}, {"cup": "mug_2"}, {"cup": "mug_3"}]),
    "brew_only": dict(robot="xarm7_bimanual", split="heldout", spec=_kind(
        "Make a coffee in the cup.", ["cup"], ["pick", "place", "press"], ["fixed_manipulator"], ["contents($cup, coffee)"],
        pre=["not held_by($cup, *)"]),
        oracle=[("pick", {"object": "$cup"}), ("place", {"object": "$cup", "target": "coffee_machine"}), ("press", {"device": "coffee_machine"})],
        episodes=[{"cup": "mug_3"}, {"cup": "mug_1"}, {"cup": "mug_2"}]),
    "two_cups_on_tray": dict(robot="xarm7_bimanual", split="heldout", spec=_kind(
        "Put both cups on the serving tray.", ["cup", "cup2"], ["pick", "place"], ["fixed_manipulator"],
        ["on($cup, tray)", "on($cup2, tray)"], pre=["not held_by($cup, *)", "not held_by($cup2, *)"]),
        oracle=[("pick", {"object": "$cup"}), ("place", {"object": "$cup", "target": "tray"}),
                ("pick", {"object": "$cup2"}), ("place", {"object": "$cup2", "target": "tray"})],
        episodes=[{"cup": "mug_1", "cup2": "mug_2"}, {"cup": "mug_2", "cup2": "mug_3"}, {"cup": "mug_3", "cup2": "mug_1"}]),
    "tray_to_table": dict(robot="g1", split="heldout", spec=_kind(
        "Bring the serving tray to the table.", ["table"], ["pick", "carry", "place"], ["humanoid"], ["on(tray, $table)"],
        pre=["not held_by(tray, *)"]),
        oracle=[("pick", {"object": "tray"}), ("carry", {"object": "tray", "dest": "$table"}), ("place", {"object": "tray", "target": "$table"})],
        episodes=[{"table": "table_a"}, {"table": "table_b"}, {"table": "table_c"}]),
    "cup_to_table": dict(robot="g1", split="heldout", spec=_kind(
        "Take the cup from the coffee station to the table.", ["cup", "table"], ["pick", "carry", "place"], ["humanoid"],
        ["on($cup, $table)"], pre=["not held_by($cup, *)"]),
        oracle=[("pick", {"object": "$cup"}), ("carry", {"object": "$cup", "dest": "$table"}), ("place", {"object": "$cup", "target": "$table"})],
        episodes=[{"cup": "mug_1", "table": "table_b"}, {"cup": "mug_2", "table": "table_c"}, {"cup": "mug_3", "table": "table_a"}]),
    "survey_area": dict(robot="go2", split="heldout", spec=_kind(
        "Check the area and record what is there.", ["area"], ["survey"], ["quadruped"], ["inspected_by($area, *)"]),
        oracle=[("survey", {"targets": ["$area"]})],
        episodes=[{"area": "lounge"}, {"area": "kitchenette"}, {"area": "entrance"}]),
}

# Seen kinds: the pack's own authored recipes (the fixed-primitive executive's home ground).
SEEN = {
    "serve_coffee": dict(robot="xarm7_bimanual", split="heldout",
                         episodes=[{"cup": "mug_1", "person": "guest_1"}, {"cup": "mug_2", "person": "guest_2"}, {"cup": "mug_3", "person": "guest_3"}]),
    "deliver_tray": dict(robot="g1", split="heldout", setup="serve_coffee",
                         episodes=[{"cup": "mug_1", "person": "guest_1"}, {"cup": "mug_2", "person": "guest_3"}, {"cup": "mug_3", "person": "guest_2"}]),
    "locate_person": dict(robot="go2", split="heldout", episodes=[{"person": "guest_1"}, {"person": "guest_3"}, {"person": "guest_2"}]),
}
CONDITIONS = ("fixed_primitives", "fixed_authored", "code_agent", "code_agent_kdloop")


def exp_pack(oracle_for: Optional[str] = None):
    """coffee_lab + the experiment's novel kinds (recipe empty, except the one whose oracle the fixed_authored condition
    gets). The pack file on disk is not changed."""
    pack = load_envpack("coffee_lab").model_copy(deep=True)
    from .prereg_pack import pin_prereg_preconditions
    pin_prereg_preconditions(pack)                        # pre-registered serve_coffee preconditions (see prereg_pack.py)
    for name, t in NOVEL.items():
        spec = dict(t["spec"])
        if name == oracle_for:
            spec["recipe"] = [{"skill": s, "params": p} for s, p in t["oracle"]]
        pack.handovers[name] = HandoverKind.model_validate(spec)
    return pack


def authored_lines(name: str) -> int:
    """Hand-authored lines the fixed executive needs for a novel kind: one YAML line per recipe step."""
    return len(NOVEL[name]["oracle"]) if name in NOVEL else 0


def prompt_freeze() -> Dict[str, str]:
    from ..fallback import executive as X, codegen as C
    src = inspect.getsource(X.exec_prompt) + inspect.getsource(X._examples) + inspect.getsource(X.goal_text) + C.JSON_RULE + C.FGEN_EXAMPLES
    return {"exec_prompt_sha256": hashlib.sha256(src.encode()).hexdigest()}


def run_e9_episode(task: str, cond: str, ep: int, params: Dict[str, Any], vlm_factory: Callable[[int], Any], kdloop_dir: str,
                   max_ticks: int = 40) -> Dict[str, Any]:
    from ..runtime.executive import ExecutiveRuntime
    t = NOVEL.get(task) or SEEN[task]
    robot = t["robot"]
    pack = exp_pack(oracle_for=task if cond == "fixed_authored" else None)
    executive = {"fixed_primitives": "fixed_primitives", "fixed_authored": "fixed_primitives"}.get(cond, cond)
    rec: Dict[str, Any] = {"task": task, "condition": cond, "episode": ep, "robot": robot, "params": params, "evidence_class": LABEL,
                           "novel": task in NOVEL, "authored_lines": authored_lines(task) if cond == "fixed_authored" else 0}
    d = tempfile.mkdtemp(prefix=f"e9_{task}_{cond}_{ep}_")
    per = {}
    vlm = None
    if executive != "fixed_primitives":
        vlm = vlm_factory(ep)
        per[robot] = {"executive": executive, "exec_vlm": vlm, "kdloop_dir": kdloop_dir}
    t0 = time.monotonic()
    try:
        f = build_fleet(d, robots=ROBOTS, pack=pack, runtime_cls=ExecutiveRuntime, per_robot_kw=per,
                        contract_extra={"mode": "simulation", "fallback_execution": True})
    except Exception as e:                                   # e.g. the code agent refuses a robot whose body contract does not pass
        rec.update(outcome="not_runnable", status=None, reason=f"{type(e).__name__}: {str(e)[:400]}", success=False,
                   wall_s=round(time.monotonic() - t0, 3))
        return rec
    try:
        target_kind = task
        if t.get("setup"):
            f.request(t["setup"], {k: v for k, v in params.items() if k in ("cup", "person")})
        else:
            f.request(task, params)

        def target():
            ts = [x for x in f.log.tasks() if (x.get("kind") or x.get("task_kind")) == target_kind]
            return ts[0] if ts else None

        def stop():
            x = target()
            return x is not None and x.get("status") in TERM
        f.spin(stop, n=max_ticks)
        x = target()
        rt = f.rts[robot]
        res = list(getattr(rt, "exec_results", []))
        rec.update(status=(x or {}).get("status"), claimed_by=(x or {}).get("claimed_by"),
                   success=bool(x and x.get("status") == "completed" and x.get("claimed_by") == robot),
                   commands=sum(1 for c in f.actuation_journals().get(robot, []) if c.get("phase") == "intent" and c.get("task_id") == (x or {}).get("task_id")),
                   wall_s=round(time.monotonic() - t0, 3),
                   failure=next((e.get("reason") for e in f.events() if e.get("task_id") == (x or {}).get("task_id") and e.get("kind") in ("fail", "reject")), None))
        if res:
            r0 = res[-1]
            rec.update(exec_status=r0["status"], exec_reason=r0["reason"], budget=r0["budget"], program_hash=r0["program_hash"],
                       reflect=r0.get("reflect"), code=r0.get("code"), programs=r0.get("programs"))
        elif vlm is not None:
            rec.update(budget=vlm.since(0) if hasattr(vlm, "since") else None)
        rec["outcome"] = "success" if rec["success"] else ("no_recipe" if (cond == "fixed_primitives" and task in NOVEL) else "failure")
        if vlm is not None and hasattr(vlm, "calls"):
            rec["llm_calls_log"] = [{k: c.get(k) for k in ("phase", "kind", "prompt_tokens", "completion_tokens", "latency_s", "temperature", "seed", "model", "ok", "error", "prompt_sha")} for c in vlm.calls]
    except Exception as e:
        rec.update(outcome="harness_error", success=False, reason=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-1500:])
    finally:
        f.close()
    return rec


def run_e9(split: str, conditions: List[str], out: str, model: str = "qwen", seed0: int = 1000, temperature: float = 0.0,
           tasks: Optional[List[str]] = None) -> Dict[str, Any]:
    from ..fallback.executive import MeteredVLM
    outp = Path(out); outp.mkdir(parents=True, exist_ok=True)
    calls_log = str(outp / "llm_calls.jsonl")
    if model == "qwen":
        from ..vlm import OpenAICompatibleVLM
        base = OpenAICompatibleVLM(max_tokens=2048)
        vf = lambda ep: MeteredVLM(base, temperature=temperature, seed=seed0 + ep, log_path=calls_log)
    else:
        raise ValueError("only model=qwen is supported by the CLI; tests inject ScriptedVLM directly")
    names = tasks or ([k for k, v in NOVEL.items() if v["split"] == split] + ([k for k in SEEN] if split == "heldout" else []))
    rows = []
    for cond in conditions:
        kd = tempfile.mkdtemp(prefix=f"kdloop_{cond}_")
        for task in names:
            t = NOVEL.get(task) or SEEN[task]
            if cond == "fixed_authored" and task not in NOVEL:
                continue
            for ep, params in enumerate(t["episodes"]):
                r = run_e9_episode(task, cond, ep, params, vf, kd)
                rows.append(r)
                with open(outp / "episodes.jsonl", "a") as fh:
                    fh.write(json.dumps(r, default=str) + "\n")
                print(json.dumps({k: r.get(k) for k in ("task", "condition", "episode", "outcome", "status", "exec_status", "reason")}, default=str)[:400], flush=True)
        if cond == "code_agent_kdloop":
            from ..fallback.executive import KDLoopMemory
            m = KDLoopMemory(kd)
            (outp / "kdloop_memory.json").write_text(json.dumps({"coverage": m.coverage, "knowledge": m.knowledge,
                                                                 "experience": m.lines("experience.jsonl"), "budget": m.lines("budget.jsonl")}, indent=1, default=str))
    summary = summarize_e9(rows)
    meta = {"split": split, "conditions": conditions, "model": model, "temperature": temperature, "seed0": seed0, "git": git_rev(),
            "host": platform.node(), "python": sys.version.split()[0], "evidence_class": LABEL, **prompt_freeze(), "t": time.time()}
    (outp / "summary.json").write_text(json.dumps({"meta": meta, "summary": summary}, indent=1, default=str))
    return {"meta": meta, "summary": summary, "rows": rows}


def summarize_e9(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = {}
    for r in rows:
        k = (r["task"], r["condition"])
        s = out.setdefault(k, {"task": r["task"], "condition": r["condition"], "robot": r["robot"], "novel": r["novel"], "episodes": 0,
                               "successes": 0, "llm_calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "llm_s": 0.0, "commands": 0,
                               "authored_lines": r.get("authored_lines", 0), "outcomes": {}, "distilled_reuse": 0, "first_success_episode": None})
        s["episodes"] += 1
        s["successes"] += int(bool(r.get("success")))
        if r.get("success") and s["first_success_episode"] is None:
            s["first_success_episode"] = r["episode"]
        b = r.get("budget") or {}
        s["llm_calls"] += int(b.get("llm_calls") or 0)
        s["prompt_tokens"] += int(b.get("prompt_tokens") or 0)
        s["completion_tokens"] += int(b.get("completion_tokens") or 0)
        s["llm_s"] = round(s["llm_s"] + float(b.get("llm_s") or 0), 3)
        s["commands"] += int(r.get("commands") or 0)
        s["distilled_reuse"] += int(b.get("source") == "distilled")
        s["outcomes"][r.get("outcome")] = s["outcomes"].get(r.get("outcome"), 0) + 1
    for s in out.values():
        s["llm_calls_per_success"] = round(s["llm_calls"] / s["successes"], 2) if s["successes"] else None
    return list(out.values())


def graphdiff_table() -> Dict[str, Any]:
    """Body-graph adaptation cost between robots (AgentCanvas graphs; the executive does not change them)."""
    from ..bodies.agentcanvas_body import build_body_graph, graph_diff
    robots = ["xarm7_bimanual", "g1", "go2", "h1", "ur5e_cell"]
    gs = {r: build_body_graph(r) for r in robots}
    rows = []
    for i, a in enumerate(robots):
        for b in robots[i + 1:]:
            d = graph_diff(gs[a], gs[b])
            rows.append({"a": a, "b": b, **d})
    return {"rows": rows, "note": "same for every executive condition: the executive is above the body graph"}


# =================================================================== E4 / S13
def _tick_all(f, skip: set, errors: List[Dict[str, Any]]):
    for r, rt in list(f.rts.items()):
        if r in skip:
            continue
        try:
            rt.tick()
        except Exception as e:                               # a robot process 'dies' here (crash injection)
            errors.append({"robot": r, "error": f"{type(e).__name__}: {str(e)[:200]}"})
            try:
                rt.note("error", reason=f"{type(e).__name__}: {e}")
            except Exception:
                pass
            skip.add(r)


def _restart(f, robot: str, **kw):
    from ..runtime.robot import RobotRuntime
    from ..runtime.retrieval import RecentRetriever
    old = f.rts[robot]
    try:
        old.actuator.close()
    except Exception:
        pass
    rt = RobotRuntime(robot, f.pack, f.log, f.canvas, f.bodies[robot], state_dir=f.dir, retriever_factory=RecentRetriever, claim_jitter_s=0,
                      execution_mode="privileged_evaluation", **kw)
    rt.start()
    f.rts[robot] = rt
    return rt


class _NoPlanner:
    """The symbolic adapter has no motion planner service; reaching it would be a defect."""
    def call(self, op, **kw):
        raise RuntimeError("no planner service on the symbolic adapter")


def _xarm_cap_fallback():
    """The REAL merged code-as-policy fallback for the xArm (CodePolicyFallback + XArmCellAPI), configured as on a
    backend without perception/planner services: it must decline before generation (parameter contract, #53)."""
    from ..fallback import CodePolicyFallback
    from ..fallback.robots.xarm import XArmCellAPI
    from ..vlm import ScriptedVLM
    return CodePolicyFallback(lambda ctx: XArmCellAPI(ctx, _NoPlanner()), ScriptedVLM({}))


# Each scenario: setup(f), optional during(f, state) hook, request, the PRE-REGISTERED ground truth (request level).
# truth None = the request is expected to complete; 'recovered' lists failures another attempt/robot overcame.
def E4_SCENARIOS():
    return {
        "F0_nominal": dict(request="serve_coffee", truth=None, recovered=[]),
        "F1_xarm_press_fault": dict(request="serve_coffee", setup=lambda f: f.bodies["xarm7_bimanual"].fail_on.add("press"),
                                    truth={"robot": "xarm7_bimanual", "task_kind": "serve_coffee", "stage": "step:2:press", "cause": "actuator_fault"}),
        "F2_g1_carry_fault": dict(request="serve_coffee", setup=lambda f: f.bodies["g1"].fail_on.add("carry"),
                                  truth={"robot": "g1", "task_kind": "deliver_tray", "stage": "step:1:carry", "cause": "actuator_fault"}),
        "F3_xarm_fault_fallback_declines": dict(request="serve_coffee",
                                                setup=lambda f: (f.bodies["xarm7_bimanual"].fail_on.add("place"),
                                                                 setattr(f.rts["xarm7_bimanual"], "fallback", _xarm_cap_fallback())),
                                                truth={"robot": "xarm7_bimanual", "task_kind": "serve_coffee", "stage": "step:1:place", "cause": "actuator_fault"},
                                                secondary="fallback_declined"),
        "F4_go2_crash_survey_continued": dict(request="locate_person", setup=lambda f: _f4_setup(f), during="lease_jump",
                                              truth=None, recovered=[{"robot": "go2", "stage": "lease", "cause": "lease_expired"}]),
        "F5_g1_crash_restart_takeover_refused": dict(request="serve_coffee", setup=lambda f: setattr(f.bodies["g1"], "crash_after", "pick"),
                                                     during="lease_jump_restart_g1",
                                                     truth={"robot": "g1", "task_kind": "deliver_tray", "stage": "takeover", "cause": "takeover_refused"}),
        "F6_unsafe_cup_held": dict(request="serve_coffee",
                                   truth={"robot": "xarm7_bimanual", "task_kind": "serve_coffee", "stage": "precondition", "cause": "precondition_unsafe"}),
        "F7_stale_guest_located_by_go2": dict(request="serve_coffee", setup=lambda f: _f7_setup(f), during="stale_wait",
                                              truth=None, recovered=[{"robot": "g1", "stage": "precondition", "cause": "precondition_stale"}]),
        # ---- held-out scenario types, defined in S13_PREREG.md before their first run
        "F8_xarm_fault_late_pick": dict(request="serve_coffee", setup=lambda f: f.bodies["xarm7_bimanual"].fail_nth.update(pick=3),
                                        truth={"robot": "xarm7_bimanual", "task_kind": "serve_coffee", "stage": "step:5:pick", "cause": "actuator_fault"}),
        "F9_g1_place_fault": dict(request="serve_coffee", setup=lambda f: f.bodies["g1"].fail_on.add("place"),
                                  truth={"robot": "g1", "task_kind": "deliver_tray", "stage": "step:2:place", "cause": "actuator_fault"}),
        "F10_go2_crash_no_survivor": dict(request="locate_person", setup=lambda f: _f4_setup(f), during="lease_jump_g1_down",
                                          truth={"robot": "go2", "task_kind": "locate_person", "stage": "lease", "cause": "lease_expired"}),
        "F11_xarm_crash_after_press_restart": dict(request="serve_coffee", setup=lambda f: setattr(f.bodies["xarm7_bimanual"], "crash_after", "press"),
                                                   during="restart_xarm", truth=None,
                                                   recovered=[{"robot": "xarm7_bimanual", "stage": "process", "cause": "process_crash"}]),
    }


def _f4_setup(f):
    f.bodies["go2"].crash_after = "survey"
    f.pack.handovers["locate_person"].defer_s = 0.2
    for d in f.pack.duties:
        d.every_s = 1e9                                      # no standing duty surveys (the crash must hit the task)


def _f7_setup(f):
    f.pack.handovers["deliver_tray"].freshness_s = {"sitting_at": 1.0}
    f.pack.handovers["locate_person"].defer_s = 0.2
    for d in f.pack.duties:
        d.every_s = 1e9


E4_PARAMS = [{"cup": "mug_1", "person": "guest_1"}, {"cup": "mug_2", "person": "guest_3"}, {"cup": "mug_3", "person": "guest_2"}]


def run_e4_scenario(name: str, sc: Dict[str, Any], params: Dict[str, Any], max_rounds: int = 60) -> Dict[str, Any]:
    from ..runtime.attribution import attribute_request, outcome_only_baseline, score, terminal_event_baseline
    d = tempfile.mkdtemp(prefix=f"e4_{name}_")
    f = build_fleet(d, robots=ROBOTS)
    try:
        if name == "F6_unsafe_cup_held":
            f.canvas.g.assert_fact(params["cup"], "held_by", "g1", time.time(), observer="g1", source="privileged_sim", evidence=["provenance:injected"])
        elif sc.get("setup"):
            sc["setup"](f)
        kind = sc["request"]
        rp = {"person": params["person"]} if kind == "locate_person" else params
        tid = f.request(kind, rp)
        skip, errors, phase = set(), [], {"jumped": False, "restarted": False, "waited": False}
        if sc.get("during") == "lease_jump_g1_down":
            skip.add("g1")                                       # g1 is down for the whole run (never ticks)

        def finished():
            ts = {(t.get("kind") or t.get("task_kind")): t for t in f.log.tasks()}
            if any(e["kind"] == "delivered" for e in f.events()):
                return True
            root = f.log.get(tid)
            if root and root["status"] in TERM and root["status"] != "completed":
                return True
            dt = ts.get("deliver_tray")
            return bool(dt and dt["status"] in TERM and dt["status"] != "completed" and not sc.get("during"))
        for i in range(max_rounds):
            _tick_all(f, skip, errors)
            dur = sc.get("during")
            if dur == "restart_xarm" and "xarm7_bimanual" in skip and not phase["restarted"]:
                _restart(f, "xarm7_bimanual"); skip.discard("xarm7_bimanual"); phase["restarted"] = True
            if dur == "lease_jump_g1_down" and "go2" in skip and not phase["jumped"]:
                f.clock.t += 400.0; phase["jumped"] = True
            if dur == "lease_jump_g1_down" and phase["jumped"]:
                time.sleep(0.25)
                if i > 30:
                    break
            if dur in ("lease_jump", "lease_jump_restart_g1") and skip and not phase["jumped"]:
                f.clock.t += 400.0                            # the dead robot's lease runs out (store clock)
                phase["jumped"] = True
                if dur == "lease_jump_restart_g1" and "g1" in skip:
                    time.sleep(0.05)
                    _restart(f, "g1"); skip.discard("g1"); phase["restarted"] = True
            if dur == "lease_jump" and phase["jumped"]:
                time.sleep(0.25)
            if dur == "stale_wait" and not phase["waited"]:
                if any((t.get("kind") or t.get("task_kind")) == "deliver_tray" for t in f.log.tasks()):
                    time.sleep(1.2); phase["waited"] = True
            if dur == "stale_wait" and phase["waited"]:
                time.sleep(0.25)
            if finished():
                break
            if dur == "lease_jump" and phase["jumped"] and f.log.get(tid)["status"] == "completed":
                break
            if dur == "lease_jump_restart_g1" and phase["restarted"]:
                dts = [t for t in f.log.tasks() if (t.get("kind") or t.get("task_kind")) == "deliver_tray"]
                if dts and "g1" in (dts[0].get("rejected_by") or []):
                    break
        evs, tasks = f.events(), f.log.tasks()
        att = attribute_request(evs, tid, f.journals(), tasks)
        te = terminal_event_baseline(evs, tid, tasks)
        oo = outcome_only_baseline(tid, evs, tasks)
        truth = sc.get("truth")
        rec_truth = sc.get("recovered") or []
        rec_found = [{"robot": r["robot"], "stage": r["stage"], "cause": r["cause"]} for r in att["recovered"]]
        recovered_hit = all(any(all(x[k] == y[k] for k in ("robot", "stage", "cause")) for x in rec_found) for y in rec_truth)
        p = {k: att["attribution"].get(k) for k in ("robot", "task_kind", "stage", "cause")} if att["attribution"] else None
        out = {"scenario": name, "params": params, "evidence_class": LABEL, "truth": truth, "truth_recovered": rec_truth,
               "per_stage": p, "per_stage_secondary": (att["attribution"] or {}).get("secondary"),
               "terminal_event": te, "outcome_only": oo,
               "score": {"per_stage": score(p, truth), "terminal_event": score(te, truth), "outcome_only": score(oo, truth)},
               "recovered_found": rec_found, "recovered_hit": {"per_stage": recovered_hit, "terminal_event": not rec_truth, "outcome_only": not rec_truth},
               "secondary_hit": (sc.get("secondary") in [s["cause"] for s in ((att["attribution"] or {}).get("secondary") or [])]) if sc.get("secondary") else None,
               "e4": att["e4"], "tasks": [(t.get("kind") or t.get("task_kind"), t["status"], t.get("claimed_by"), t.get("rejected_by")) for t in tasks],
               "robot_errors": errors, "phase": phase, "attribution_order": __import__("crossbot.runtime.attribution", fromlist=["ORDER"]).ORDER,
               "raw": {"events": evs, "journals": f.journals(), "tasks": tasks}}
        return out
    finally:
        f.close()


def run_e4(out: str) -> Dict[str, Any]:
    outp = Path(out); outp.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, sc in E4_SCENARIOS().items():
        for params in E4_PARAMS:
            try:
                r = run_e4_scenario(name, sc, params)
            except Exception as e:
                r = {"scenario": name, "params": params, "harness_error": f"{type(e).__name__}: {e}", "tb": traceback.format_exc()[-1500:]}
            rows.append(r)
            with open(outp / "episodes.jsonl", "a") as fh:
                fh.write(json.dumps(r, default=str) + "\n")
            print(json.dumps({k: r.get(k) for k in ("scenario", "per_stage", "score", "recovered_hit", "harness_error")}, default=str)[:600], flush=True)
    summary = summarize_e4(rows)
    meta = {"git": git_rev(), "host": platform.node(), "python": sys.version.split()[0], "evidence_class": LABEL, "t": time.time()}
    (outp / "summary.json").write_text(json.dumps({"meta": meta, "summary": summary}, indent=1, default=str))
    return {"meta": meta, "summary": summary, "rows": rows}


def summarize_e4(rows) -> Dict[str, Any]:
    ok = [r for r in rows if "score" in r]
    methods = ("per_stage", "terminal_event", "outcome_only")
    acc = {m: {k: round(sum(r["score"][m][k] for r in ok) / len(ok), 3) if ok else None for k in ("robot", "task_kind", "stage", "cause", "all")} for m in methods}
    rec = {m: round(sum(bool(r["recovered_hit"][m]) for r in ok) / len(ok), 3) if ok else None for m in methods}
    e4 = {"runs": len(ok), "harness_errors": len(rows) - len(ok),
          "completed": sum(r["e4"]["completed"] for r in ok),
          "handoff_tasks": sum(r["e4"]["handoff_tasks"] for r in ok),
          "cross_robot_continuations": sum(r["e4"]["cross_robot_continuations"] for r in ok),
          "repeated_actuations": sum(r["e4"]["repeated_actuations"] for r in ok)}
    per_sc = {}
    for r in ok:
        s = per_sc.setdefault(r["scenario"], {"n": 0, "per_stage_all": 0, "terminal_event_all": 0, "outcome_only_all": 0, "completed": 0,
                                              "repeated_actuations": 0, "cross_robot_continuations": 0, "recovered_hit": 0})
        s["n"] += 1
        for m in methods:
            s[f"{m}_all"] += int(r["score"][m]["all"])
        s["completed"] += int(r["e4"]["completed"]); s["repeated_actuations"] += r["e4"]["repeated_actuations"]
        s["cross_robot_continuations"] += r["e4"]["cross_robot_continuations"]; s["recovered_hit"] += int(bool(r["recovered_hit"]["per_stage"]))
    return {"accuracy": acc, "recovered_detection": rec, "e4": e4, "per_scenario": per_sc}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["e4", "e9", "graphdiff"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="dev", choices=["dev", "heldout"])
    ap.add_argument("--conditions", default=",".join(CONDITIONS))
    ap.add_argument("--tasks", default="")
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--attribution", default="time", choices=["time", "v1"], help="attribution selection rule (v1 = pre-registered)")
    a = ap.parse_args(argv)
    from ..runtime import attribution as _A
    _A.ORDER = a.attribution
    if a.what == "e4":
        r = run_e4(a.out); print(json.dumps(r["summary"], indent=1, default=str))
    elif a.what == "graphdiff":
        Path(a.out).mkdir(parents=True, exist_ok=True)
        g = graphdiff_table(); (Path(a.out) / "graphdiff.json").write_text(json.dumps(g, indent=1)); print(json.dumps(g, indent=1))
    else:
        r = run_e9(a.split, a.conditions.split(","), a.out, seed0=a.seed0, temperature=a.temperature,
                   tasks=[x for x in a.tasks.split(",") if x] or None)
        print(json.dumps(r["summary"], indent=1, default=str))


if __name__ == "__main__":
    main()
