"""Paper strategies S10 / S11 experiment harness (E7, E8). Design: docs/strategies/plan.md; pre-registration:
docs/strategies/plan_PREREG.md; scenarios (frozen): docs/strategies/plan_scenarios.json.

EVIDENCE CLASS: symbolic world (crossbot.core.world.SymbolicWorld over the coffee_lab env pack) + the real RobotAgent
LangGraph loop (observe -> retrieve (GraphRAG) -> plan -> guard -> act -> analyze -> remember -> assess) + the live Qwen
planner on the Spark vLLM. No physics, no images, no trained policy, no hardware. Task success is judged by an ORACLE over
the symbolic world's ground-truth facts (evaluation only; never shown to the agent).

E7 (S10): replan = every_step (main default) | progress | detector, memory_mode = facts.
E8 (S11): memory_mode = facts (main default) | reference | none, replan = every_step.
  E8 is "memory to policy" in the paper; with no trained policy here it measures PLANNER/AGENT task success in the
  symbolic world, and is labelled so in every table.

    env -u PYTHONPATH .venv_crossbot/bin/python -m crossbot.experiments.planning_strategies --experiment E7 --set dev \
        --seeds 1 --out runs/strategies/plan/E7_dev.json
"""
from __future__ import annotations
import argparse, hashlib, json, math, os, sys, time, traceback
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from ..agent.graph import RobotAgent
from ..core.world import WorldBackend, json_key, parse_atom
from ..tasks.executor import TaskRunner

REPO = Path(__file__).resolve().parents[2]
SCENARIOS = REPO / "docs" / "strategies" / "plan_scenarios.json"
COMMON_SETUP = json.loads(SCENARIOS.read_text()).get("common_setup", []) if SCENARIOS.exists() else []
CONDITIONS = {
    "E7": {"every_step": {"replan": "every_step", "memory_mode": "facts"},
           "progress": {"replan": "progress", "memory_mode": "facts"},
           "detector": {"replan": "detector", "memory_mode": "facts"}},
    "E8": {"facts": {"replan": "every_step", "memory_mode": "facts"},
           "reference": {"replan": "every_step", "memory_mode": "reference"},
           "none": {"replan": "every_step", "memory_mode": "none"}},
}
BASELINE = {"E7": "every_step", "E8": "facts"}
# Pre-registered LLM settings (docs/strategies/plan_PREREG.md). Sent explicitly; never the server default.
LLM_SETTINGS = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "thinking": False, "max_tokens": 2048,
                "max_tokens_by_kind": {"complete": 256, "reference": 512}}
MAX_STEPS = 12
# Fixed planner rule text for ALL conditions (pre-registration amendment 1): e2e prompt v3 (cb562cd), not a compared variable.
PROMPT_RULES = "e2e_v3"


def load_scenarios(path: Path = SCENARIOS) -> Dict[str, Any]:
    raw = Path(path).read_bytes()
    d = json.loads(raw)
    d["_sha256"] = hashlib.sha256(raw).hexdigest()
    return d


# ---------------- world ops (setup and mid-run perturbations) ----------------
def _forget(world, subject: str):
    """The symbolic observation model reports each fact once per robot (delta). After an out-of-band change, let every
    robot report the subject's facts again, as a real sensor would when it next sees the object."""
    for seen in world._emitted.values():
        for k in [k for k in seen if k[0] == subject]:
            seen.discard(k)


def apply_op(tr: TaskRunner, op: List[Any]):
    w = tr.world
    kind = op[0]
    if kind == "fact_add":
        w.facts.add(op[1], op[2], op[3]); _forget(w, op[1])
    elif kind == "fact_remove":
        w.facts.remove(op[1], op[2]); _forget(w, op[1])
    elif kind == "move":                                   # object -> support, world truth and pose
        w.facts.add(op[1], "on", op[2]); w.E[op[1]]["pos"] = w.reach_point(op[2]); w.E[op[1]]["parent"] = None
        if w.E[op[1]].get("approach") is not None:         # a mobile robot approaches it where it now rests
            w.E[op[1]]["approach"] = w.E[op[2]].get("approach")
        _forget(w, op[1])
    elif kind == "seat":                                   # person sits at a table (pose next to it)
        x, y, _ = w.pos(op[2]); w.E[op[1]]["pos"] = (round(x + 0.6, 3), y, 0.0); w.facts.add(op[1], "sitting_at", op[2]); _forget(w, op[1])
    elif kind == "run":                                    # a robot executes a skill in the world and reports what it saw
        robot, step = op[1], op[2]
        res = w.execute(robot, step)
        if not res["success"]:
            raise RuntimeError(f"setup step failed: {op}: {res['failure_reason']}")
        ag = tr.agents[robot]
        for e in res.get("entities", []):
            ag.local.add_entity(**e)
        for f in res.get("facts", []):
            ag.local.assert_fact(**{**f, "t": tr_clock(tr), "observer": robot})
        tr.canvas.push(robot, ag.local)
    elif kind == "observe":
        tr.agents[op[1]].observe({})
    else:
        raise ValueError(f"unknown op {op!r}")


def tr_clock(tr) -> float:
    return 1.7e9 + next(tr._clock)


def atom_holds(world, atom: str) -> bool:
    neg, p, a, b = parse_atom(atom)
    h = world.facts.holds(a, p, b if b is not None else "*")
    return (not h) if neg else h


def judge(world, success: Dict[str, Any]) -> Dict[str, Any]:
    """success: {"any_of": [[atom, ...], ...]} -> oracle verdict over ground truth."""
    alts = success["any_of"]
    per = [[atom_holds(world, x) for x in alt] for alt in alts]
    return {"success": any(all(v) for v in per), "atoms": [dict(zip(alt, v)) for alt, v in zip(alts, per)]}


class ScenarioBody:
    """Body over the symbolic world with the scenario's pre-registered perturbations: fail_once (the N-th executed action
    fails without any effect, e.g. a slipped grasp) and external (world ops applied after N executed actions)."""
    def __init__(self, tr: TaskRunner, robot: str, perturb: Dict[str, Any]):
        self.tr, self.robot, self.p = tr, robot, perturb or {}
        self.backend = WorldBackend(tr.world)
        self.executed: List[Dict[str, Any]] = []
        self.injected: List[str] = []

    def observe(self):
        return self.backend.observe(self.robot)

    def execute(self, step):
        n = len(self.executed)
        fo = self.p.get("fail_once")
        if fo and fo["at_executed"] == n and "fail_once" not in self.injected:
            res = {"success": False, "failure_reason": fo.get("reason", "transient failure, nothing changed"), "facts": [], "entities": [], "evidence": []}
            self.injected.append("fail_once")
        else:
            res = self.backend.execute(self.robot, step)
        self.executed.append({"action": step.get("action"), "target": step.get("target"), "args": step.get("args") or {},
                              "success": bool(res.get("success")), "failure_reason": res.get("failure_reason")})
        ex = self.p.get("external")
        if ex and len(self.executed) == ex["after_executed"] and "external" not in self.injected:
            for op in ex["ops"]:
                apply_op(self.tr, op)
            self.injected.append("external")
        return res


# ---------------- LLM ----------------
class LoggingLLM:
    """Wraps the planner client; logs every call (kind, settings, usage, finish_reason, latency, prompt + reply)."""
    def __init__(self, inner, log: List[Dict[str, Any]]):
        self.inner, self.log = inner, log
        self.model = getattr(inner, "model", None)

    def json(self, prompt, images=None, kind=""):
        t0 = time.time()
        rec = {"kind": kind, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(), "prompt_chars": len(prompt), "prompt": prompt}
        try:
            out = self.inner.json(prompt, images=images, kind=kind)
            rec.update(ok=True, parsed=out)
            return out
        except Exception as e:
            rec.update(ok=False, error=f"{type(e).__name__}: {str(e)[:500]}")
            raise
        finally:
            last = getattr(self.inner, "last", {}) or {}
            rec.update(wall_s=round(time.time() - t0, 3), latency_s=last.get("latency_s"), usage=last.get("usage"),
                       finish_reason=last.get("finish_reason"), request=last.get("request"), reply=last.get("text"))
            self.log.append(rec)


def make_llm(seed: int, settings: Optional[Dict[str, Any]] = None):
    from ..vlm import OpenAICompatibleVLM
    s = dict(LLM_SETTINGS, **(settings or {}))
    return OpenAICompatibleVLM(temperature=s["temperature"], top_p=s["top_p"], top_k=s["top_k"], seed=seed, thinking=s["thinking"],
                               max_tokens=s["max_tokens"], max_tokens_by_kind=s["max_tokens_by_kind"], timeout=180)


# ---------------- one run ----------------
def setup(scn: Dict[str, Any], common: Optional[List[Any]] = None) -> TaskRunner:
    tr = TaskRunner("coffee_lab", use_agentcanvas=False)
    for op in (COMMON_SETUP if common is None else common):  # world completion applied before anyone observes (amendment 2)
        apply_op(tr, op)
    for r in tr.agents:                                    # every robot reports what it sees first (shared memory)
        tr.agents[r].observe({})
    for op in scn.get("setup", []):
        apply_op(tr, op)
    return tr


def run_one(scn: Dict[str, Any], experiment: str, condition: str, seed: int, llm_factory: Callable[[int], Any] = make_llm,
            max_steps: int = MAX_STEPS, prompt_rules: str = PROMPT_RULES) -> Dict[str, Any]:
    cfg = dict(CONDITIONS[experiment][condition], prompt_rules=prompt_rules)
    tr = setup(scn)
    robot = scn["robot"]
    before = judge(tr.world, scn["success"])
    body = ScenarioBody(tr, robot, scn.get("perturb"))
    log: List[Dict[str, Any]] = []
    llm = LoggingLLM(llm_factory(seed), log)
    agent = RobotAgent(tr.manifests[robot], body, tr.canvas, llm, local=tr.agents[robot].local, analyze_with_vlm=False,
                       clock=lambda: tr_clock(tr), **cfg)
    t0 = time.time()
    err = None
    try:
        out = agent.run(scn["goal"], max_steps=max_steps)
    except Exception as e:                                 # malformed JSON, HTTP error: recorded as a failed run, never retried
        out = {"history": [], "outcome": "error", "warnings": []}
        err = f"{type(e).__name__}: {str(e)[:400]}"
    wall = time.time() - t0
    verdict = judge(tr.world, scn["success"])
    usage = [c.get("usage") or {} for c in log]
    kinds: Dict[str, int] = {}
    for c in log:
        kinds[c["kind"]] = kinds.get(c["kind"], 0) + 1
    hist = out.get("history", [])
    claimed = out.get("outcome") == "completed"
    return {
        "scenario": scn["id"], "set": scn["set"], "experiment": experiment, "condition": condition, "seed": seed, "robot": robot,
        "goal": scn["goal"], "config": cfg, "memory_dependent": scn.get("memory_dependent", False), "tags": scn.get("tags", []),
        "success": verdict["success"], "success_before": before["success"], "oracle": verdict["atoms"],
        "outcome": out.get("outcome"), "completion": out.get("completion"), "claimed_complete": claimed,
        "false_completion": claimed and not verdict["success"], "error": err,
        "executed": body.executed, "n_executed": len(body.executed), "n_exec_failed": sum(1 for x in body.executed if not x["success"]),
        "n_suppressed": sum(1 for h in hist if h.get("suppressed")), "steps": out.get("step"), "optimal_actions": scn.get("optimal_actions"),
        "llm_calls": kinds, "llm_calls_total": len(log),
        "prompt_tokens": sum(u.get("prompt_tokens") or 0 for u in usage), "completion_tokens": sum(u.get("completion_tokens") or 0 for u in usage),
        "llm_latency_s": round(sum(c.get("latency_s") or 0 for c in log), 3), "wall_s": round(wall, 3),
        "parse_errors": sum(1 for c in log if not c.get("ok")), "truncated": sum(1 for c in log if c.get("finish_reason") == "length"),
        "replans": out.get("replans", []), "injected": body.injected, "warnings": (out.get("warnings") or [])[-8:],
        "escalation": out.get("escalation"), "calls": log,
    }


# ---------------- aggregation ----------------
def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (None, None)
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (round((c - h) / d, 3), round((c + h) / d, 3))


def mcnemar_exact(b: int, c: int) -> Optional[float]:
    n = b + c
    if n == 0:
        return None
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return round(min(1.0, 2 * p), 4)


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 3) if xs else None


def _median(xs):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    m = len(xs) // 2
    return xs[m] if len(xs) % 2 else round((xs[m - 1] + xs[m]) / 2, 3)


def summarize(runs: List[Dict[str, Any]], experiment: str) -> Dict[str, Any]:
    conds = list(CONDITIONS[experiment])
    out: Dict[str, Any] = {"conditions": {}, "paired_vs_baseline": {}, "per_scenario": {}}
    for c in conds:
        R = [r for r in runs if r["condition"] == c]
        k, n = sum(r["success"] for r in R), len(R)
        out["conditions"][c] = {
            "n": n, "success": k, "success_rate": round(k / n, 3) if n else None, "wilson95": wilson(k, n),
            "false_completion": sum(r["false_completion"] for r in R), "errors": sum(1 for r in R if r["error"]),
            "llm_calls_mean": _mean([r["llm_calls_total"] for r in R]),
            "planner_calls_mean": _mean([r["llm_calls"].get("plan", 0) for r in R]),
            "detector_calls_mean": _mean([r["llm_calls"].get("complete", 0) for r in R]),
            "reference_calls_mean": _mean([r["llm_calls"].get("reference", 0) for r in R]),
            "prompt_tokens_mean": _mean([r["prompt_tokens"] for r in R]), "completion_tokens_mean": _mean([r["completion_tokens"] for r in R]),
            "total_tokens_mean": _mean([r["prompt_tokens"] + r["completion_tokens"] for r in R]),
            "llm_latency_s_median": _median([r["llm_latency_s"] for r in R]), "llm_latency_s_mean": _mean([r["llm_latency_s"] for r in R]),
            "wall_s_median": _median([r["wall_s"] for r in R]),
            "executed_mean": _mean([r["n_executed"] for r in R]), "exec_failed_mean": _mean([r["n_exec_failed"] for r in R]),
            "parse_errors": sum(r["parse_errors"] for r in R), "truncated": sum(r["truncated"] for r in R),
            "outcomes": {o: sum(1 for r in R if r["outcome"] == o) for o in sorted({r["outcome"] for r in R})},
        }
        if any(r["memory_dependent"] for r in R):
            M = [r for r in R if r["memory_dependent"]]
            out["conditions"][c]["memory_dependent"] = {"n": len(M), "success": sum(r["success"] for r in M), "wilson95": wilson(sum(r["success"] for r in M), len(M))}
    base = BASELINE[experiment]
    key = lambda r: (r["scenario"], r["seed"])
    B = {key(r): r for r in runs if r["condition"] == base}
    for c in conds:
        if c == base:
            continue
        b = cc = 0
        for r in runs:
            if r["condition"] != c or key(r) not in B:
                continue
            bs, cs = B[key(r)]["success"], r["success"]
            b += int(bs and not cs); cc += int(cs and not bs)
        out["paired_vs_baseline"][c] = {"baseline": base, "baseline_only_success": b, "condition_only_success": cc, "mcnemar_exact_p": mcnemar_exact(b, cc)}
    for s in sorted({r["scenario"] for r in runs}):
        out["per_scenario"][s] = {c: f"{sum(r['success'] for r in runs if r['scenario'] == s and r['condition'] == c)}/"
                                     f"{sum(1 for r in runs if r['scenario'] == s and r['condition'] == c)}" for c in conds}
    return out


# ---------------- scenario validity (not a result): oracle plan solves it, memory holds what it must ----------------
def check_scenario(scn: Dict[str, Any]) -> Dict[str, Any]:
    from ..tasks.executor import mem_holds
    tr = setup(scn)
    mem_ok = {}
    for atom in scn.get("memory_check", []):
        _, p, a, b = parse_atom(atom)
        mem_ok[atom] = bool(mem_holds(tr.canvas.g, a, p, b))
    before = judge(tr.world, scn["success"])["success"]
    body = ScenarioBody(tr, scn["robot"], scn.get("perturb"))
    for step in scn["oracle_plan"]:
        r = body.execute(step)
        if not r["success"] and body.injected and body.executed[-1]["failure_reason"] == (scn.get("perturb") or {}).get("fail_once", {}).get("reason"):
            r = body.execute(step)                         # the injected transient failure: repeat once
        if not r["success"]:
            return {"id": scn["id"], "ok": False, "why": f"oracle step {step} failed: {r['failure_reason']}", "memory": mem_ok}
    after = judge(tr.world, scn["success"])["success"]
    ok = after and all(mem_ok.values()) and (before == (scn["optimal_actions"] == 0))
    return {"id": scn["id"], "ok": ok, "success_before": before, "success_after_oracle": after, "memory": mem_ok}


def check_all(path: Path = SCENARIOS) -> List[Dict[str, Any]]:
    return [check_scenario(s) for s in load_scenarios(path)["scenarios"]]


# ---------------- report tables (markdown) from result JSON ----------------
def report_tables(doc: Dict[str, Any]) -> str:
    e, s = doc["experiment"], doc["summary"]
    L = [f"**{e} {doc['set']}** · evidence class: {doc['evidence_class']} · scenarios sha256 `{doc['scenarios_sha256'][:12]}` · head `{doc['git_head'][:7]}` · "
         f"rules `{doc.get('prompt_rules', 'main')}` · {doc['llm']['model']} T={doc['llm']['temperature']} top_p={doc['llm']['top_p']} top_k={doc['llm']['top_k']} seeds {doc['llm']['seeds']}", "",
         "| condition | success | Wilson 95% | false compl. | errors | LLM calls/run | plan | complete | reference | prompt tok/run | compl. tok/run | LLM s/run (median) | executed/run | failed exec/run | trunc. | parse err. |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c, v in s["conditions"].items():
        L.append(f"| `{c}` | {v['success']}/{v['n']} ({v['success_rate']}) | {v['wilson95'][0]}-{v['wilson95'][1]} | {v['false_completion']} | {v['errors']} | "
                 f"{v['llm_calls_mean']} | {v['planner_calls_mean']} | {v['detector_calls_mean']} | {v['reference_calls_mean']} | {v['prompt_tokens_mean']} | "
                 f"{v['completion_tokens_mean']} | {v['llm_latency_s_median']} | {v['executed_mean']} | {v['exec_failed_mean']} | {v['truncated']} | {v['parse_errors']} |")
    L += ["", "| vs baseline | baseline-only successes | condition-only successes | exact McNemar p |", "|---|---|---|---|"]
    for c, v in s["paired_vs_baseline"].items():
        L.append(f"| `{c}` vs `{v['baseline']}` | {v['baseline_only_success']} | {v['condition_only_success']} | {v['mcnemar_exact_p']} |")
    conds = list(s["conditions"])
    L += ["", "| scenario | " + " | ".join(f"`{c}`" for c in conds) + " |", "|---|" + "---|" * len(conds)]
    for sc, v in s["per_scenario"].items():
        L.append(f"| {sc} | " + " | ".join(v[c] for c in conds) + " |")
    L += ["", "| condition | outcomes |", "|---|---|"]
    for c, v in s["conditions"].items():
        L.append(f"| `{c}` | " + ", ".join(f"{k}: {n}" for k, n in v["outcomes"].items()) + " |")
    return "\n".join(L)


def _worker(args):
    scn, experiment, condition, seed, rules = args
    try:
        return run_one(scn, experiment, condition, seed, prompt_rules=rules)
    except Exception as e:                                 # harness/setup failure: recorded, run not retried
        return {"scenario": scn["id"], "experiment": experiment, "condition": condition, "seed": seed, "harness_error": f"{type(e).__name__}: {e}",
                "trace": traceback.format_exc()[-1500:]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="scenario validity only (oracle plans, memory checks); no LLM")
    ap.add_argument("--report", default=None, help="print markdown tables for a result JSON")
    ap.add_argument("--experiment", choices=list(CONDITIONS))
    ap.add_argument("--set", choices=["dev", "heldout"])
    ap.add_argument("--seeds", default="1")
    ap.add_argument("--conditions", default=None)
    ap.add_argument("--workers", type=int, default=2)           # <= 2 concurrent LLM requests (one per worker)
    ap.add_argument("--scenarios", default=str(SCENARIOS))
    ap.add_argument("--out", default=None)
    ap.add_argument("--prompt-rules", default=PROMPT_RULES, choices=["main", "e2e_v3"])
    a = ap.parse_args(argv)
    if a.report:
        print(report_tables(json.loads(Path(a.report).read_text())))
        return
    if a.check:
        res = check_all(Path(a.scenarios))
        for r in res:
            print(json.dumps(r))
        bad = [r for r in res if not r["ok"]]
        print(f"{len(res) - len(bad)}/{len(res)} scenarios valid")
        raise SystemExit(1 if bad else 0)
    if not (a.experiment and a.set and a.out):
        ap.error("--experiment, --set and --out are required for a run")
    if a.workers > 2:
        raise SystemExit("at most 2 concurrent LLM requests (coordinator rule)")
    S = load_scenarios(Path(a.scenarios))
    scns = [s for s in S["scenarios"] if s["experiment"] == a.experiment and s["set"] == a.set]
    conds = a.conditions.split(",") if a.conditions else list(CONDITIONS[a.experiment])
    seeds = [int(x) for x in a.seeds.split(",")]
    jobs = [(s, a.experiment, c, sd, a.prompt_rules) for s in scns for sd in seeds for c in conds]
    head = os.popen(f"git -C {REPO} rev-parse HEAD").read().strip()
    dirty = bool(os.popen(f"git -C {REPO} status --porcelain --untracked-files=no").read().strip())
    print(f"head {head} dirty={dirty} prompt_rules={a.prompt_rules}", flush=True)
    print(f"{a.experiment} {a.set}: {len(scns)} scenarios x {len(seeds)} seeds x {len(conds)} conditions = {len(jobs)} runs; scenarios sha256 {S['_sha256']}", flush=True)
    t0 = time.time()
    res = []
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    calls_path = out.with_suffix(".calls.jsonl")
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(a.workers) as pool, open(calls_path, "w") as cf:
        for r in pool.imap_unordered(_worker, jobs):
            for c in r.pop("calls", []) or []:
                cf.write(json.dumps({"scenario": r["scenario"], "condition": r["condition"], "seed": r["seed"], **c}, default=str) + "\n")
            res.append(r)
            print(f"[{len(res)}/{len(jobs)} {time.time() - t0:6.0f}s] {r['scenario']:<8} {r['condition']:<11} seed={r['seed']} "
                  + (f"HARNESS_ERROR {r.get('harness_error')}" if "harness_error" in r else
                     f"success={r['success']} outcome={r['outcome']} completion={r.get('completion')} exec={r['n_executed']} calls={r['llm_calls']} "
                     f"tok={r['prompt_tokens'] + r['completion_tokens']} {r['error'] or ''}"), flush=True)
    ok = [r for r in res if "harness_error" not in r]
    doc = {"schema": "crossbot.strategy_results/v1", "experiment": a.experiment, "set": a.set, "evidence_class": "symbolic world + live LLM planner",
           "scenarios_sha256": S["_sha256"], "llm": {"model": make_llm(0).model, **LLM_SETTINGS, "seeds": seeds}, "max_steps": MAX_STEPS,
           "git_head": head, "git_dirty": dirty, "prompt_rules": a.prompt_rules, "started": t0, "wall_s": round(time.time() - t0, 1),
           "harness_errors": [r for r in res if "harness_error" in r], "summary": summarize(ok, a.experiment), "runs": ok,
           "calls_log": str(calls_path), "calls_log_sha256": hashlib.sha256(calls_path.read_bytes()).hexdigest()}
    out.write_text(json.dumps(doc, indent=1, default=str))
    print(json.dumps(doc["summary"]["conditions"], indent=1))
    print("->", out)


if __name__ == "__main__":
    main()
