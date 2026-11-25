"""Controlled embodiment-swap evaluation; strict frozen-core and memory checks."""
import hashlib
import json
import statistics
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from .planner import cognitive_fingerprint


class JSONLLogger:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, kind, **fields):
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"event": kind, "timestamp": time.time(), **fields}, sort_keys=True) + "\n")


def run_trial(task, embodiment, registry, planner, memory, adapter, log_path,
              max_retries=1, checkpointer=None):
    """Run a trial strictly through compiled LangGraph StateGraph (no alternate executor)."""
    from .langgraph_agent import build_graph
    logger = JSONLLogger(log_path)
    trial_id = uuid.uuid4().hex
    before = memory.fingerprint()
    cognitive_hash = cognitive_fingerprint(planner)
    capability = registry.manifest(embodiment)
    logger.write("trial_start", trial_id=trial_id, embodiment=embodiment,
                 task=task.to_dict(), cognitive_hash=cognitive_hash,
                 memory_hash=before, policy=capability.get("policy"),
                 backend=type(adapter).__name__)
    adapter.reset()
    started = time.monotonic()
    graph = build_graph(task, embodiment, registry, planner, memory, adapter, logger,
                        trial_id, max_retries=max_retries, checkpointer=checkpointer)
    initial = {"task": task.to_dict(), "embodiment": embodiment,
               "capabilities": capability, "violations": 0, "recoveries": 0,
               "executed": 0, "proposed": 0, "failure_code": None,
               "success": False, "index": 0, "attempts": 0}
    result = graph.invoke(initial,
                          config={"configurable": {"thread_id": trial_id}},
                          recursion_limit=100)
    after = memory.fingerprint()
    if before != after:
        raise AssertionError("Memory changed during frozen trial")
    elapsed = time.monotonic() - started
    planning_time = float(result.get("planning_latency_s", 0))
    report = {"trial_id": trial_id, "embodiment": embodiment,
              "task_id": task.task_id, "success": bool(result.get("success", False)),
              "capability_violations": result["violations"],
              "proposed_actions": result["proposed"],
              "executed_actions": result["executed"],
              "recoveries": result["recoveries"],
              "planning_latency_s": round(planning_time, 6),
              "execution_latency_s": round(max(0.0, elapsed-planning_time), 6),
              "failure_code": result.get("failure_code"),
              "memory_hash": before, "cognitive_hash": cognitive_hash,
              "policy": capability.get("policy"),
              "backend": type(adapter).__name__,
              "orchestrator": "langgraph.StateGraph"}
    logger.write("trial_end", **report)
    return report


def summarize(reports):
    groups = {}
    for report in reports:
        groups.setdefault(report["embodiment"], []).append(report)
    results = {}
    for robot, trials in groups.items():
        n = len(trials)
        actions = sum(t["proposed_actions"] for t in trials)
        results[robot] = {"trials": n, "success_rate": sum(t["success"] for t in trials)/n,
                          "capability_violation_rate": sum(t["capability_violations"] for t in trials)/actions if actions else 0,
                          "mean_recoveries": statistics.mean(t["recoveries"] for t in trials),
                          "mean_planning_latency_s": statistics.mean(t["planning_latency_s"] for t in trials),
                          "mean_execution_latency_s": statistics.mean(t["execution_latency_s"] for t in trials),
                          "cognitive_hashes": sorted({t["cognitive_hash"] for t in trials}),
                          "memory_hashes": sorted({t["memory_hash"] for t in trials})}
    if len({t["cognitive_hash"] for t in reports}) > 1:
        raise ValueError("Experiment mixes cognitive cores; not a controlled frozen-core comparison")
    if len({t["memory_hash"] for t in reports}) > 1:
        raise ValueError("Experiment mixes memory snapshots; separate memory ablations")
    return results


def retention(source_rate, target_rate):
    return None if source_rate == 0 else target_rate/source_rate
