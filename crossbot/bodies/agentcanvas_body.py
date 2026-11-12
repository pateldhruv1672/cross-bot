"""One AgentCanvas body graph per robot system (G1, bimanual xArm-7, Go2).

Body graph:  request -> <robot>_bridge -> crossbot_perceive -> graphOut(result)
  * <robot>_bridge is the ONLY robot-specific node (generated on demand for any resume id): it talks to that robot's sensors/skills
    (backend "symbolic" now; "isaac"/"ros" backends plug in here: Go2 Nav2, xArm cuRobo/Cloak via sim_node, G1 WBC).
  * crossbot_perceive is shared: normalises observations/effects into memory entities and facts.
graph_diff() between two robots' body graphs is the reported adaptation cost (nodes/config that changed).
"""
from __future__ import annotations
import json
from typing import Any, Dict, List, Optional

_BACKENDS: Dict[str, Any] = {}       # backend name -> object with observe(robot)/execute(robot, step)


def register_backend(name: str, backend) -> None:
    _BACKENDS[name] = backend


def _register_nodes():
    from app.agent_loop.builtin_nodes import register_node
    from app.components.bases import BaseCanvasNode, PortDef

    class _Bridge(BaseCanvasNode):
        robot = ""
        input_ports = [PortDef("request", "ANY")]
        output_ports = [PortDef("raw", "ANY")]

        async def forward(self, inputs: dict, ctx) -> dict:
            req = inputs["request"]; be = _BACKENDS[self.config.get("backend", "symbolic")]
            raw = be.observe(self.robot) if req.get("mode") == "observe" else be.execute(self.robot, req["step"])
            return {"raw": {"mode": req.get("mode"), **raw}}

    global _BRIDGE_BASE
    _BRIDGE_BASE = _Bridge
    classes = []

    class Perceive(BaseCanvasNode):
        node_type = "crossbot_perceive"
        display_name = "Cross-Bot perceive"
        description = "Normalise bridge output into memory entities/facts (robot-independent)"
        input_ports = [PortDef("raw", "ANY")]
        output_ports = [PortDef("result", "ANY")]

        async def forward(self, inputs: dict, ctx) -> dict:
            raw = dict(inputs["raw"])
            raw["facts"] = [f for f in raw.get("facts", []) if f.get("subject") and f.get("predicate")]
            return {"result": raw}

    class Request(BaseCanvasNode):
        node_type = "crossbot_request"
        display_name = "Cross-Bot request"
        description = "Emits the request held in config (observe, or execute a step) - the body graph's entry"
        input_ports = []
        output_ports = [PortDef("request", "ANY")]

        async def forward(self, inputs: dict, ctx) -> dict:
            return {"request": self.config.get("request", {"mode": "observe"})}

    for c in classes + [Perceive, Request]:
        register_node(c)
    return True


_REGISTERED = False
_BRIDGE_BASE = None
_BRIDGES: Dict[str, Any] = {}


def ensure_bridge(robot: str) -> str:
    """Register the <robot>_bridge node type on first use, for ANY robot id (robots come from resumes, not code)."""
    global _REGISTERED
    if not _REGISTERED:
        _REGISTERED = _register_nodes()
    ntype = f"{robot}_bridge"
    if robot not in _BRIDGES:
        from app.agent_loop.builtin_nodes import register_node
        cls = type(f"Bridge_{robot}", (_BRIDGE_BASE,), {"node_type": ntype, "robot": robot, "display_name": f"{robot} bridge",
                                                      "description": f"Sensors and skills of {robot} (backend from config)"})
        register_node(cls)
        _BRIDGES[robot] = cls
    return ntype


def build_body_graph(robot: str, backend: str = "symbolic"):
    ensure_bridge(robot)
    from app.graph_sdk import Graph
    g = Graph(name=f"{robot}_body", eval_graph=False)
    req = g.add("crossbot_request", id="request")
    br = g.add(f"{robot}_bridge", id="bridge", backend=backend)
    pc = g.add("crossbot_perceive", id="perceive")
    out = g.graph_out("result")
    req.out("request") >> br.in_("request")
    br.out("raw") >> pc.in_("raw")
    pc.out("result") >> out.in_("value")
    return g


def graph_diff(a, b) -> Dict[str, Any]:
    da, db = a.to_dict(), b.to_dict()
    na = {n["id"]: (n["type"], json.dumps(n.get("config", {}), sort_keys=True)) for n in da["nodes"]}
    nb = {n["id"]: (n["type"], json.dumps(n.get("config", {}), sort_keys=True)) for n in db["nodes"]}
    changed = sorted(k for k in set(na) & set(nb) if na[k] != nb[k])
    return {"nodes_a": len(na), "nodes_b": len(nb), "changed": changed, "added": sorted(set(nb) - set(na)), "removed": sorted(set(na) - set(nb)),
            "edges_same": sorted((e["source"], e["target"]) for e in da["edges"]) == sorted((e["source"], e["target"]) for e in db["edges"])}


class AgentCanvasBody:
    """Body interface for the LangGraph agent, executed through the robot's AgentCanvas body graph."""
    def __init__(self, robot: str, backend: str = "symbolic"):
        self.robot = robot
        self.graph = build_body_graph(robot, backend)

    def _run(self, request: Dict[str, Any]) -> Dict[str, Any]:
        node = next(n for n in self.graph.definition.nodes if n.id == "request")
        node.config["request"] = request
        return self.graph.run(load_nodesets=False)["result"]

    def observe(self) -> Dict[str, Any]:
        return self._run({"mode": "observe"})

    def execute(self, step: Dict[str, Any]) -> Dict[str, Any]:
        return self._run({"mode": "execute", "step": step})
