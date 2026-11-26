"""Station memory for the perceived coffee chain: every perception result is written to the shared graph memory
(crossbot.memory.MemoryGraph on Neo4j) as a measured observation, and the chain reads its goals BACK from memory through a
fresh graph loaded from the database, never from the perceiving process's own variables. A different robot (G1, Go2) can
therefore write the same entities and this runner, or another embodiment's runner, reads them unchanged: the portability
experiment swaps the writer.

Entities (stable ids, resolved by fiducial id / Cosmos + SAM 3, so identity_confidence 1.0):
  espresso_machine (pose + yaw), handover_coaster, serving_tray (pose + yaw): static objects, fused over views;
  customer_cup: entity type "cup", tracked as DYNAMIC (last-seen pose) because the robots move it between observations.
Only disposable test databases are accepted (crossbot.memory.testdb.is_disposable); the shared :7687 is refused."""
from __future__ import annotations
import math
import os
import time
from typing import Dict, List, Optional, Sequence

import numpy as np

DEFAULT_ENV = "~/.config/crossbot/crossbot-neo4j-test-aruco.env"
DYNAMIC_TYPES = ("person", "cup")
SHARED_NS_PREFIX = "test:agent_teams:"     # agent-team runs: one namespace per run on the shared database, written and read back by every robot


def _yaw_quat(yaw_deg: float) -> List[float]:
    h = math.radians(float(yaw_deg)) / 2.0
    return [0.0, 0.0, math.sin(h), math.cos(h)]          # x, y, z, w (crossbot.memory.spatial convention)


def _quat_yaw(q: Optional[Sequence[float]]) -> Optional[float]:
    if q is None:
        return None
    x, y, z, w = [float(v) for v in q]
    return math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


class StationMemory:
    def __init__(self, namespace: str, env_path: Optional[str] = None, robot: str = "xarm_cell"):
        from crossbot.memory import testdb
        from crossbot.memory.store_neo4j import Neo4jStore
        from crossbot.memory.graph import MemoryGraph
        path = os.path.expanduser(env_path or os.environ.get("CROSSBOT_MEMORY_ENV", DEFAULT_ENV))
        e = testdb._parse(path)
        if not testdb.is_disposable(e["NEO4J_URI"]) and not str(namespace).startswith(SHARED_NS_PREFIX):
            raise RuntimeError(f"refusing non-disposable memory database {e['NEO4J_URI']} for namespace {namespace!r} "
                               f"(the shared database is allowed only for {SHARED_NS_PREFIX}* run namespaces)")
        self.uri, self.ns, self.robot = e["NEO4J_URI"], namespace, robot
        self._MG = MemoryGraph
        self.store = Neo4jStore(e["NEO4J_URI"], e["NEO4J_USER"], e["NEO4J_PASSWORD"], e.get("NEO4J_DATABASE", "neo4j"))
        self.mg = MemoryGraph(self.store, namespace=namespace, dynamic_types=DYNAMIC_TYPES)
        self.log: List[Dict] = []

    def observe(self, eid: str, label: str, xyz: Sequence[float], yaw_deg: Optional[float] = None, sensor: str = "",
                std_m: float = 0.003, entity_type: str = "object", evidence: Sequence[str] = (), model: str = "") -> Dict:
        from crossbot.memory import spatial as S
        from . import memory_bridge as MB
        stamp = time.time()
        obs = S.ObjectObservation(robot=self.robot, sensor=sensor, stamp=stamp, frame_id="world", position=[float(v) for v in xyz],
                                  label=label, score=1.0, position_std=float(std_m),
                                  orientation=None if yaw_deg is None else _yaw_quat(yaw_deg), entity_id=eid,
                                  identity_confidence=1.0, evidence=list(evidence), model=model, source="perception")
        out = self.mg.ingest_observation(obs, MB.frame_transform("world", stamp, declared_identity=True), entity_type=entity_type)
        rec = {"op": "write", "entity": eid, "xyz": [round(float(v), 5) for v in xyz], "yaw_deg": None if yaw_deg is None else round(float(yaw_deg), 3),
               "sensor": sensor, "robot": self.robot, "observation": out.get("observation"), "held": bool(out.get("held"))}
        self.log.append(rec)
        return rec

    def recall(self, eid: str, reader: str = "xarm_cell") -> Optional[Dict]:
        """Goal read-back: a FRESH MemoryGraph loaded from Neo4j (what any robot process would see)."""
        g = self._MG(self.store, namespace=self.ns, dynamic_types=DYNAMIC_TYPES)
        est = g.poses.get(g.canonical(eid)) if eid in g.entities else None
        if est is None:
            self.log.append({"op": "read", "entity": eid, "reader": reader, "found": False}); return None
        r = {"xyz": [float(v) for v in est.position], "yaw_deg": _quat_yaw(est.orientation), "std_m": float(est.std),
             "observers": list(est.observers or []), "n_obs": int(est.n_obs), "status": est.status}
        w = next((x for x in reversed(self.log) if x["op"] == "write" and x["entity"] == eid), None)
        d = {"op": "read", "entity": eid, "reader": reader, "found": True, "xyz": [round(v, 5) for v in r["xyz"]],
             "yaw_deg": None if r["yaw_deg"] is None else round(r["yaw_deg"], 3), "observers": r["observers"], "n_obs": r["n_obs"]}
        if w:
            d["vs_last_write_mm"] = round(float(np.linalg.norm(np.subtract(r["xyz"], w["xyz"]))) * 1e3, 3)
        self.log.append(d)
        return r
