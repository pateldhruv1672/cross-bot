"""Run one goal end to end at the symbolic/kinematic level with the generalized core.

The same command serves every environment: only --env-pack (and optionally --registry) change.
  python tools/arch/run_symbolic.py --env-pack coffee_lab --goal "bring guest_1 a coffee"
  python tools/arch/run_symbolic.py --env-pack datacenter --goal "one of the servers needs its RAM replaced" --planner llm --agents llm
  python tools/arch/run_symbolic.py --env-pack datacenter --onboard h1 --onboard ur5e_cell=bench --exclude xarm7_bimanual
--planner llm   : goal -> task graph by the vLLM Qwen endpoint (crossbot.vlm.OpenAICompatibleVLM; key from the env file, never printed)
--agents llm    : each step is planned by the chosen robot's own LangGraph agent with the same LLM (pinned fallback recorded)
Output: runs/arch/<pack>_<stamp>.json (plan, allocations with candidates/refusals, bindings from memory, ledger with
evidence, world log with policy keys and statuses) and a short summary on stdout.
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from crossbot.skills import load_catalog, load_registry           # noqa: E402
from crossbot.tasks import LLMDecomposer, ScriptedDecomposer, TaskRunner   # noqa: E402


class CountingLLM:
    def __init__(self, inner):
        self.inner, self.calls = inner, []

    def json(self, prompt, images=None, kind=""):
        t = time.time()
        try:
            out = self.inner.json(prompt, images=images, kind=kind)
            self.calls.append({"kind": kind, "s": round(time.time() - t, 2), "ok": True})
            return out
        except Exception as e:
            self.calls.append({"kind": kind, "s": round(time.time() - t, 2), "ok": False, "error": f"{type(e).__name__}: {e}"[:300]})
            raise


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--env-pack", required=True)
    ap.add_argument("--registry", default=None, help="policy registry file (default: the pack's)")
    ap.add_argument("--goal", default=None)
    ap.add_argument("--task", default=None, help="task template id (scripted planner)")
    ap.add_argument("--planner", choices=["scripted", "llm"], default="scripted")
    ap.add_argument("--agents", choices=["pinned", "llm"], default="pinned")
    ap.add_argument("--variant", default=None)
    ap.add_argument("--onboard", action="append", default=[], help="robot id (mobile, default spawn) or id=mount_entity")
    ap.add_argument("--exclude", action="append", default=[])
    ap.add_argument("--retriever", choices=["graphrag", "recent"], default="graphrag")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    dep = {}
    for o in a.onboard:
        k, _, v = o.partition("=")
        dep[k] = v or None
    llm = None
    if a.planner == "llm" or a.agents == "llm":
        from crossbot.vlm import OpenAICompatibleVLM
        llm = CountingLLM(OpenAICompatibleVLM(max_tokens=1200))
    rf = None
    if a.retriever == "recent":
        from crossbot.tasks.executor import _RecentRetriever as rf
    tr = TaskRunner(a.env_pack, registry=a.registry, variant=a.variant, deployments=dep, exclude_robots=tuple(a.exclude),
                    agent_llm=llm if a.agents == "llm" else None, retriever_factory=rf, log=lambda m: print(m, flush=True))
    goal = a.goal or (tr.pack.tasks[a.task].examples[0] if a.task and tr.pack.tasks[a.task].examples else None) or next(iter(tr.pack.tasks.values())).description
    if a.planner == "llm":
        graph, info = LLMDecomposer(llm).decompose(goal, tr.pack, tr.catalog)
    else:
        graph, info = ScriptedDecomposer((lambda g: (a.task, {})) if a.task else None).decompose(goal, tr.pack, tr.catalog)
    print(f"plan ({info['decomposer']}): task={graph.template} params={graph.params}", flush=True)
    rep = tr.run(graph, info, use_llm_agents=a.agents == "llm")
    rep["llm_calls"] = llm.calls if llm else []
    rep["command"] = " ".join(["python tools/arch/run_symbolic.py"] + (argv or sys.argv[1:]))
    out = Path(a.out or REPO / "runs" / "arch" / f"{a.env_pack}_{time.strftime('%Y%m%d_%H%M%S')}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1, default=str))
    print("\nallocations:")
    for s in rep["steps"]:
        ch = (s.get("attempts") or [{}])[-1].get("chosen") or {}
        print(f"  {s['id']:<20} {s['status']:<14} {str(s.get('robot') or '-'):<16} policy={ch.get('policy', {}).get('key')} ({ch.get('policy', {}).get('status')})"
              + (f"  reason: {s.get('reason')[:160]}" if s.get("reason") else ""))
    print("bindings:", {k: v["value"] for k, v in rep["bindings"].items()})
    print("success:", rep["success"])
    print(f"achieved={rep['achieved']} deviations={len(rep['deviations'])} llm_calls={len(rep['llm_calls'])} wall={rep['wall_s']} s -> {out}")
    return rep


if __name__ == "__main__":
    main()
