"""One G1 process running the LangGraph team (replaces crossbot.runtime.robot for the G1 only; the other robots keep
their own processes). Same wiring as the robot runtime: the body backend (symbolic world service or the physics bridge),
the shared canvas and the handover log in one Neo4j namespace.

    python -m crossbot.agents.team.g1.main --pack coffee_lab --ns <ns> --world 127.0.0.1:<port> --state-dir <dir>
"""
from __future__ import annotations

import argparse
import os
import signal
import time
import traceback

from crossbot.core.envpack import load_envpack
from crossbot.core.resume import load_resumes
from crossbot.memory.canvas import SharedCanvas
from crossbot.memory.events import EventLog
from crossbot.memory.store_neo4j import Neo4jStore
from crossbot.runtime.logclient import HandoverLog
from crossbot.runtime.robot import GuardedBody, LocalState
from crossbot.runtime.task_planner import CosmosClient
from crossbot.runtime.world_service import WorldClient
from crossbot.skills.catalog import load_catalog
from crossbot.skills.registry import load_registry
from crossbot.tasks import handover as H

from . import team
from .context import TeamContext

QWEN_URL = os.environ.get("CROSSBOT_G1_PLANNER_URL", "http://127.0.0.1:8002/v1")
QWEN_MODEL = os.environ.get("CROSSBOT_G1_PLANNER_MODEL", "qwen3.5-35b-a3b")


def build_context(robot, pack_name, ns, world, state_dir, execution_mode="privileged_evaluation"):
    store = Neo4jStore.from_env()
    canvas = SharedCanvas(store, ns)
    pack = load_envpack(pack_name)
    host, port = world.rsplit(":", 1)
    client = WorldClient((host, int(port)), os.environ["CROSSBOT_WORLD_KEY"].encode(), robot)
    state = LocalState(os.path.join(state_dir, robot, "state.json"))
    body = GuardedBody(client, robot, canvas, state)
    validator = lambda kind, payload, refs: (("; ".join(H.validate_payload(pack, payload, known=set(canvas.g.entities) | set(canvas.g.regions))) or None)
                                             if payload.get("schema") else None)
    log = HandoverLog(EventLog(store, ns, validator=validator))
    os.environ.setdefault("CROSSBOT_PLANNER_THINKING", "off")              # Qwen planning with thinking off (JSON in the reply)
    planner = CosmosClient(url=QWEN_URL, model=QWEN_MODEL, timeout_s=180, max_tokens=1500)
    cat = load_catalog()
    ctx = TeamContext(me=robot, pack=pack, catalog=cat, registry=load_registry(pack.registry), resume=load_resumes()[robot], canvas=canvas,
                      log=log, body=body, planner=planner, state=state, state_dir=state_dir, execution_mode=execution_mode)
    return ctx


def main(argv=None):
    ap = argparse.ArgumentParser(description="G1 LangGraph team process")
    ap.add_argument("--robot", default="g1"); ap.add_argument("--pack", required=True); ap.add_argument("--ns", required=True)
    ap.add_argument("--world", required=True); ap.add_argument("--state-dir", required=True)
    ap.add_argument("--execution-mode", choices=["deployment", "privileged_evaluation"], default="privileged_evaluation")
    ap.add_argument("--max-s", type=float, default=1800); ap.add_argument("--tick-s", type=float, default=2.0)
    a = ap.parse_args(argv)
    ctx = build_context(a.robot, a.pack, a.ns, a.world, a.state_dir, a.execution_mode)
    from crossbot.agent.graph import open_checkpointer
    graph = team.build(ctx, checkpointer=open_checkpointer(os.path.join(a.state_dir, a.robot, "team_checkpoints.sqlite")))
    stop = {"v": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(v=True))
    ctx.state.d["runs"] += 1; ctx.state.save()
    ctx.body.b.observe()                                    # take my actuators (session) before announcing
    ctx.body.observe_full()                                 # what I can see from where I stand -> shared memory
    ctx.log.publish("robot_online", ctx.me, payload={"skills": ctx.caps, "embodiment": ctx.resume.embodiment_class, "agent": "g1-langgraph-team",
                                                     "agents": ["planner", "navigation", "tray_verifier", "safety", "memory_audit"],
                                                     "planner_model": QWEN_MODEL, "backend": ctx.body.b.contract.get("backend"),
                                                     "execution_mode": a.execution_mode},
                    event_id=f"online:{ctx.me}:{ctx.state.d['runs']}:{os.getpid()}")
    ctx.note("team", "online", reason=f"caps {ctx.caps}")
    t0, n = time.time(), 0
    while not stop["v"] and time.time() - t0 < a.max_s:
        n += 1
        task = ctx.state.d.get("team_task")
        thread = f"{ctx.me}|{task['id']}|{task['token']}" if task else f"{ctx.me}|idle|{n}"
        init = {"phase": ctx.state.d.get("team_phase") or "idle", "task": task, "notes": [], "history": [], "planner_calls": 0}
        try:
            out = graph.invoke(init, config={"configurable": {"thread_id": thread}, "recursion_limit": 400})
            if out.get("outcome") == "completed":
                ctx.note("team", "task_completed", task=(out.get("task") or {}).get("id"))
        except Exception as e:
            ctx.note("team", "error", reason=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-2000:])
        time.sleep(a.tick_s)
    ctx.note("team", "offline")


if __name__ == "__main__":
    main()
