"""Read-only café workflow chain status for a run (Kit-free; team venv). Prints one JSON object:
  registered  current sitting_at / customer_at facts (Neo4j, run namespace)
  tasks       EventLog tasks by task kind (serve_coffee, deliver_tray, locate_person, ...) with their last transition and
              the robot that claimed them; counts by kind and status
  served      served(<customer>, <delivery task>) facts (written only after a sensor-verified delivery)
  lastCmd     last executed host command and its result per robot (live/host_journal.jsonl)
  stages      the seven chain stages of the full-workflow job, each true/false from the records above
It only runs MATCH queries and reads files, so it can run next to a live run.

    python tools/e2e/chain_probe.py --run <run dir>     (namespace from <run>/run_spec.json)
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
TRANSITIONS_SKIP = ("formation_telemetry", "robot_online", "robot_offline")


def _j(s):
    try:
        return json.loads(s) if isinstance(s, str) else (s or {})
    except Exception:
        return {}


def neo4j_part(ns):
    from crossbot.memory.store_neo4j import Neo4jStore
    s = Neo4jStore.from_env()
    facts = s.run("MATCH (f:Fact {ns:$ns}) WHERE f.valid_to IS NULL AND f.predicate IN ['sitting_at','customer_at'] "
                  "RETURN f.predicate AS p, f.subject AS s, f.obj_id AS o, f.observer AS ob, f.valid_from AS t", ns=ns)
    served = s.run("MATCH (f:Fact {ns:$ns}) WHERE f.predicate = 'served' "
                   "RETURN f.predicate AS p, f.subject AS s, f.obj_id AS o, f.observer AS ob, f.valid_from AS t", ns=ns)
    evs = s.run("MATCH (e:TaskEvent {ns:$ns}) WHERE NOT e.kind IN $skip RETURN e.seq AS seq, e.kind AS k, e.producer AS p, "
                "e.payload_json AS pj, e.result_json AS rj, e.id AS id, e.task_id AS tid ORDER BY e.seq", ns=ns, skip=list(TRANSITIONS_SKIP))
    tasks = {}
    for e in evs:
        pj, rj = _j(e["pj"]), _j(e["rj"])
        tid = e.get("tid") or pj.get("task_id") or rj.get("task") or pj.get("task") or (e["id"] if e["k"] == "offer" else None)
        if not tid:
            continue
        t = tasks.setdefault(str(tid), {"kind": None, "offeredBy": None, "claimedBy": None, "last": None, "seen": [], "transitions": []})
        if e["k"] == "offer":
            t["kind"] = pj.get("kind") or t["kind"]; t["offeredBy"] = e["p"]
        if e["k"] in ("claim", "ack", "accept"):
            t["claimedBy"] = e["p"]
        t["last"] = e["k"]; t["transitions"].append(f'{e["k"]}:{e["p"]}')
        if e["k"] not in t["seen"]:
            t["seen"].append(e["k"])
    by = {}
    for t in tasks.values():
        k = t["kind"] or "unknown"; by.setdefault(k, {}); by[k][t["last"]] = by[k].get(t["last"], 0) + 1
        t["transitions"] = t["transitions"][-12:]
    return {"registered": facts, "served": served, "tasks": tasks, "taskCounts": by, "eventTransitions": len(evs)}


def host_part(run):
    last = {}
    p = run / "live" / "host_journal.jsonl"
    if p.exists():
        for ln in p.read_text(encoding="utf-8").splitlines():
            try:
                e = json.loads(ln)
            except Exception:
                continue
            if e.get("kind") in ("result", "command", "cmd") and e.get("robot"):
                last[e["robot"]] = {"kind": e.get("kind"), "skill": e.get("skill"), "ok": e.get("success"), "sim_t": e.get("sim_t1") or e.get("sim_t"),
                                    "why": (e.get("failure_reason") or "")[:160], "fallbacks": e.get("fallbacks")}
    return last


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--ns")
    a = ap.parse_args(argv); run = Path(a.run)
    ns = a.ns or json.loads((run / "run_spec.json").read_text(encoding="utf-8-sig")).get("namespace")
    out = {"ns": ns}
    try:
        out.update(neo4j_part(ns))
    except Exception as ex:
        out["neo4jError"] = str(ex)[:200]
    out["lastCmd"] = host_part(run)
    tk = out.get("tasks") or {}
    def any_task(kind, states=None, robot=None):
        return any(t["kind"] == kind and (states is None or any(x in states for x in t["seen"]))
                   and (robot is None or t.get("claimedBy") == robot) for t in tk.values())
    xa = (out["lastCmd"].get("xarm7_bimanual") or {}); g1 = (out["lastCmd"].get("g1") or {})
    out["stages"] = {
        "a_registered": any(f["p"] == "sitting_at" for f in out.get("registered") or []),
        "b_serve_coffee_offered": any_task("serve_coffee"),
        "c_xarm_claimed_serve": any_task("serve_coffee", ("claim", "ack", "accept"), "xarm7_bimanual"),
        "d_deliver_tray_offered": any_task("deliver_tray"),
        "e_g1_claimed_delivery": any_task("deliver_tray", ("claim", "ack", "accept"), "g1"),
        "f_delivery_completed": any_task("deliver_tray", ("complete",)),
        "g_served_fact": bool(out.get("served")),
        "fill": "unverified (profile sim-fill-unverified): never report coffee served",
        "xarmLastSkill": xa.get("skill"), "g1LastSkill": g1.get("skill"),
    }
    print(json.dumps(out, default=str))


if __name__ == "__main__":
    raise SystemExit(main())
