"""CLI: memory seeding, retrieval, trials and benchmark evaluation."""
import argparse
import json
import os
import tempfile
from pathlib import Path
from contextlib import nullcontext
from .types import Task
from .memory import MemoryStore
from .capabilities import CapabilityRegistry
from .planner import RulePlanner, BlindPlanner, OpenAICompatibleVLM
from .adapters import MockRobot, RemoteIsaacRobot
from .benchmark import run_trial, summarize, retention

ROOT = Path(__file__).resolve().parent.parent


def run(args):
    task = Task.from_dict(json.loads(Path(args.task).read_text()))
    registry = CapabilityRegistry(args.registry)
    if args.planner == "rule":
        planner = RulePlanner()
    elif args.planner == "blind":
        planner = BlindPlanner()
    else:
        if not args.vlm_endpoint or not args.vlm_model:
            raise ValueError("--planner vlm requires --vlm-endpoint and --vlm-model")
        planner = OpenAICompatibleVLM(args.vlm_endpoint, args.vlm_model, os.getenv("VLM_API_KEY", ""))
    outputs = []
    checkpoint_context = nullcontext(None)
    if args.checkpoint_db:
        from langgraph.checkpoint.sqlite import SqliteSaver
        Path(args.checkpoint_db).parent.mkdir(parents=True, exist_ok=True)
        checkpoint_context = SqliteSaver.from_conn_string(args.checkpoint_db)
    policy_urls = (json.loads(Path(args.policy_urls_file).read_text()) if args.policy_urls_file else {})
    memory = MemoryStore(args.memory, writable=False)
    try:
        with checkpoint_context as checkpointer:
            for name in args.embodiments:
                for idx in range(args.trials):
                    adapter = (MockRobot(name, task, fail_first_pick=args.fail_first_pick)
                               if args.backend == "mock" else RemoteIsaacRobot(
                                   registry.manifest(name).get("sim_robot", name), task, base_url=args.sim_url,
                                   policy_url=policy_urls.get(name, args.policy_url), max_actions=args.max_actions,
                                   expected_policy=registry.manifest(name).get("policy"),
                                   expected_kind=registry.manifest(name).get("policy_backend")))
                    result = run_trial(task, name, registry, planner, memory, adapter,
                        Path(args.output)/"traces.jsonl", max_retries=args.retries,
                        checkpointer=checkpointer)
                    print(f"{name} trial {idx+1}/{args.trials} success={result['success']} failure={result['failure_code']}")
                    outputs.append(result)
    finally:
        memory.close()
    summary = summarize(outputs)
    if len(args.embodiments) >= 2:
        src, dest = args.embodiments[:2]
        summary["transfer"] = {"from": src, "to": dest,
            "retention": retention(summary[src]["success_rate"], summary[dest]["success_rate"])}
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output/"trials.json").write_text(json.dumps(outputs, indent=2))
    (output/"summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description="Cognitive portability benchmark")
    sub = parser.add_subparsers(dest="command", required=True)
    seed = sub.add_parser("seed-memory")
    seed.add_argument("--database", default="data/memory.sqlite")
    seed.add_argument("--snapshot", default="data/seed_snapshot.json")
    query = sub.add_parser("memory-query")
    query.add_argument("--database", default="data/memory.sqlite")
    query.add_argument("text")
    trial = sub.add_parser("benchmark")
    trial.add_argument("--registry", default=str(ROOT/"configs/robots.json"))
    trial.add_argument("--task", default=str(ROOT/"configs/tasks/pick_red_ball.json"))
    trial.add_argument("--memory", default="data/memory.sqlite")
    trial.add_argument("--output", default="results/demo")
    trial.add_argument("--embodiments", nargs="+", default=["xarm_left", "xarm_right"])
    trial.add_argument("--trials", type=int, default=3)
    trial.add_argument("--backend", choices=["mock", "isaac"], default="mock")
    trial.add_argument("--planner", choices=["rule", "blind", "vlm"], default="rule")
    trial.add_argument("--vlm-endpoint", default=None)
    trial.add_argument("--vlm-model", default=None)
    trial.add_argument("--sim-url", default="http://127.0.0.1:8765")
    trial.add_argument("--policy-url", default=None)
    trial.add_argument("--policy-urls-file", default=None, help="JSON mapping embodiment names to worker URLs")
    trial.add_argument("--max-actions", type=int, default=50)
    trial.add_argument("--checkpoint-db", default=None, help="Persistent LangGraph SqliteSaver database; requires graph-sqlite extra")
    trial.add_argument("--fail-first-pick", action="store_true")
    trial.add_argument("--retries", type=int, default=1)
    args = parser.parse_args()
    if args.command == "seed-memory":
        db = MemoryStore(args.database)
        db.put_entity("red_ball", "red colored ball", "world", [0.20, -0.08, 0.82],
                      {"color": "red", "category": "manipulable"}, 0.98, "overhead_camera", 0.0)
        db.put_entity("cyan_bowl", "cyan plastic bowl", "world", [0.25, 0.07, 0.78],
                      {"color": "cyan", "category": "receptacle"}, 0.98, "overhead_camera", 0.0)
        print("snapshot", args.snapshot, "hash", db.save_snapshot(args.snapshot))
        db.close()
    elif args.command == "memory-query":
        db = MemoryStore(args.database, writable=False)
        print(json.dumps(db.retrieve(args.text), indent=2))
        db.close()
    else:
        run(args)


if __name__ == "__main__":
    main()
