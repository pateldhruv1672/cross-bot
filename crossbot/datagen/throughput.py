"""Throughput instrumentation for the multi-table collector (collector-throughput fix D). Pure Python, no Isaac.

Measurement only: nothing here changes what an expert sees. PlannerLog records every planner call (op, status,
service-reported `_s`, client wall time, request size, table id). BusyMeter integrates the table-busy fraction over
physics ticks. Timer accumulates per-component wall time (physics, render, record, planner)."""
from __future__ import annotations
import math
from typing import Any, Dict, List, Optional


def pct(v: List[float], q: float) -> Optional[float]:
    if not v:
        return None
    s = sorted(v); k = (len(s) - 1) * q / 100.0; lo, hi = math.floor(k), math.ceil(k)
    return round(s[lo] + (s[hi] - s[lo]) * (k - lo), 4)


def planner_status(out: Any) -> str:
    """Coarse status of a planner reply: error (service exception), ok/fail (dicts with success), result (plain value)."""
    if not isinstance(out, dict):
        return "result"
    if "error" in out and out.get("success") is False:
        return "error"
    if "success" in out:
        return "ok" if out.get("success") else "fail"
    if set(out) <= {"result", "_s"}:
        return "result"
    return "other"


class PlannerLog:
    def __init__(self):
        self.calls: List[Dict[str, Any]] = []

    def add(self, op: str, table: Optional[int], req_bytes: int, wall_s: float, service_s: Optional[float], status: str,
            batch: Optional[int] = None) -> Dict[str, Any]:
        rec = {"op": op, "table": table, "batch": batch, "req_bytes": int(req_bytes), "wall_s": round(float(wall_s), 4),
               "service_s": None if service_s is None else float(service_s), "status": status}
        self.calls.append(rec); return rec

    def summary(self, calls: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        c = self.calls if calls is None else calls
        by: Dict[str, Dict[str, Any]] = {}
        for r in c:
            d = by.setdefault(r["op"], {"n": 0, "wall": [], "svc": [], "status": {}, "req_bytes": []})
            d["n"] += 1; d["wall"].append(r["wall_s"]); d["req_bytes"].append(r["req_bytes"])
            if r["service_s"] is not None:
                d["svc"].append(r["service_s"])
            d["status"][r["status"]] = d["status"].get(r["status"], 0) + 1
        ops = {op: {"n": d["n"], "status": d["status"], "wall_s_sum": round(sum(d["wall"]), 3), "wall_s_p50": pct(d["wall"], 50),
                    "wall_s_p95": pct(d["wall"], 95), "wall_s_max": pct(d["wall"], 100), "service_s_sum": round(sum(d["svc"]), 3),
                    "service_s_p50": pct(d["svc"], 50), "service_s_p95": pct(d["svc"], 95), "req_bytes_p50": pct(d["req_bytes"], 50)}
               for op, d in sorted(by.items())}
        per_table: Dict[str, float] = {}
        for r in c:
            per_table[str(r["table"])] = round(per_table.get(str(r["table"]), 0.0) + r["wall_s"], 3)
        return {"n": len(c), "wall_s_sum": round(sum(r["wall_s"] for r in c), 3),
                "service_s_sum": round(sum(r["service_s"] or 0.0 for r in c), 3), "ops": ops, "wall_s_by_table": per_table}


class BusyMeter:
    """Table-busy fraction: for every physics tick, (#tables running an episode) / n_tables, averaged over ticks."""
    def __init__(self, n_tables: int):
        self.n = int(n_tables); self.ticks = 0; self.busy = 0

    def tick(self, n_busy: int) -> None:
        if not 0 <= n_busy <= self.n:
            raise ValueError(f"busy {n_busy} outside 0..{self.n}")
        self.ticks += 1; self.busy += int(n_busy)

    def fraction(self) -> Optional[float]:
        return round(self.busy / (self.ticks * self.n), 4) if self.ticks else None


class Timer:
    def __init__(self):
        self.s: Dict[str, float] = {}; self.v: Dict[str, List[float]] = {}

    def add(self, key: str, seconds: float, keep: bool = True) -> None:
        self.s[key] = self.s.get(key, 0.0) + float(seconds)
        if keep:
            self.v.setdefault(key, []).append(float(seconds) * 1e3)

    def summary(self) -> Dict[str, Any]:
        return {k: {"sum_s": round(self.s[k], 3), "n": len(self.v.get(k, [])), "p50_ms": pct(self.v.get(k, []), 50),
                    "p95_ms": pct(self.v.get(k, []), 95)} for k in sorted(self.s)}


def instrumented_call(conn, msg: Dict[str, Any], timeout_s: float, log: "PlannerLog", table=None, batch=None):
    """Send one planner request and wait for the reply, recording it in `log`. Wire bytes are identical to
    Connection.send(msg) (which is send_bytes(ForkingPickler.dumps(msg))); pickling once lets the request size be
    logged for free. Returns (reply or None on timeout, record)."""
    import time
    from multiprocessing.reduction import ForkingPickler
    buf = ForkingPickler.dumps(msg); t0 = time.perf_counter()
    conn.send_bytes(buf)
    if not conn.poll(timeout_s):
        rec = log.add(msg.get("op"), table, len(buf), time.perf_counter() - t0, None, "timeout", batch)
        return None, rec
    out = conn.recv(); wall = time.perf_counter() - t0
    svc = out.get("_s") if isinstance(out, dict) else None
    return out, log.add(msg.get("op"), table, len(buf), wall, svc, planner_status(out), batch)
