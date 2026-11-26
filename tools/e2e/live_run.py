"""Decentralized robot runtime on LIVE physics: the symbolic protocol harness (crossbot.runtime.harness) with the body
backend replaced by crossbot.runtime.physics_bridge.LiveWorldServer. The harness only posts the operator's request and
watches; the robots' own processes and agents do everything else.

    python -m tools.e2e.live_run --live-dir ~/Dhruv/sim-eval/e2e/live/<run> --route xarm7_bimanual=station [--route g1=g1 --route go2=go2_customer]
"""
import argparse, json, sys, time
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(REPO))
from crossbot.runtime import world_service, physics_bridge, harness   # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--live-dir", required=True); ap.add_argument("--route", action="append", default=[])
ap.add_argument("--agents", default="pinned", choices=["pinned", "llm"]); ap.add_argument("--timeout", type=float, default=3600)
ap.add_argument("--request", default="serve_coffee"); ap.add_argument("--params", default="{}")
ap.add_argument("--step-timeout", type=float, default=1800)
a = ap.parse_args()
live = Path(a.live_dir).expanduser(); live.mkdir(parents=True, exist_ok=True)
S = physics_bridge.LiveWorldServer
S.live_dir, S.routes, S.timeout_s = live, dict(r.split("=", 1) for r in a.route), a.step_timeout
world_service.WorldServer = S                                     # harness.run imports it from world_service at call time
rep = harness.run("coffee_lab", a.request, json.loads(a.params), str(live / "runtime"), agents=a.agents, timeout_s=a.timeout, keep_ns=True)
rep.update(backend="live physics bridge: " + json.dumps(S.routes) + "; other robots symbolic", physics_results=S.results,
           execution_mode="privileged_evaluation (world-model bookkeeping symbolic; live executor results attached)")
(live / "report_live.json").write_text(json.dumps(rep, indent=1, default=str))
print(json.dumps({k: rep.get(k) for k in ("namespace", "wall_s", "world_calls_by_robot", "backend")}, indent=1, default=str))
print("physics results:", json.dumps([{k: r.get(k) for k in ("robot", "skill", "params", "success", "failure_reason", "wall_s", "bridge_wait_s")} for r in S.results], default=str))
