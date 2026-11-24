"""Team mode (thesis RQ1 baseline adaptation, not in the paper): one RoboHarness instance PER ROBOT inside a concurrent
team. Each robot routes its own subtasks with its own cards, banks, bridge and agent exactly as in single-robot
RoboHarness; the only coordination is the existing Cross-Bot EventLog (crossbot.memory.events): tasks are offered with
required capabilities, robots claim first-come (atomic, fenced lease), accept with their re-verified preconditions,
run their harness episode and complete (with evidence ids) or fail/release. No outcome prediction, no negotiated
handover state: the handover location is whatever the task pack fixes (DEVIATIONS.md D-TEAM-1).

Metric: team throughput = completed tasks per wall/sim minute, plus per-task success and progress score.
"""
from __future__ import annotations
import threading, time, uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence


@dataclass
class TeamMember:
    name: str
    capabilities: Sequence[str]
    harness: Any                                  # RoboHarness bound to this robot's env adapter
    episode_for: Callable[[Dict[str, Any]], Dict[str, Any]] = lambda task: {"id": task["id"], "task": task["task_kind"], **task.get("payload", {})}
    results: List[Dict[str, Any]] = field(default_factory=list)


class TeamRunner:
    def __init__(self, members: Sequence[TeamMember], eventlog=None, lease_s: float = 600.0, poll_s: float = 0.2,
                 clock: Callable[[], float] = time.time):
        if eventlog is None:
            from crossbot.memory.events import EventLog
            eventlog = EventLog()                  # in-process backend; pass a Neo4j-backed one for the real system
        self.log, self.members, self.lease_s, self.poll_s, self.clock = eventlog, list(members), lease_s, poll_s, clock
        self.cursor = {m.name: 0 for m in self.members}
        self.done: List[Dict[str, Any]] = []
        self._lock = threading.Lock()

    def offer(self, task_kind: str, required_capabilities: Sequence[str], payload: Optional[Dict] = None,
              producer: str = "task_stream", task_id: Optional[str] = None) -> str:
        tid = task_id or f"{task_kind}-{uuid.uuid4().hex[:8]}"
        self.log.offer(tid, task_kind, producer, payload=payload or {}, required_capabilities=list(required_capabilities))
        return tid

    def _try_claim(self, m: TeamMember) -> Optional[Dict[str, Any]]:
        evs = self.log.poll(m.name, list(m.capabilities), after_seq=self.cursor[m.name])
        for e in evs:
            self.cursor[m.name] = max(self.cursor[m.name], int(e.get("seq", 0)))
        for t in self.log.tasks(statuses=["offered"]):
            if not set(t.get("required_capabilities") or []) <= set(m.capabilities):
                continue
            try:
                r = self.log.claim(t["id"], m.name, list(m.capabilities), lease_s=self.lease_s)
            except Exception:
                continue                           # someone else claimed first
            if r.get("accepted") and r.get("token"):
                return {"task": t, "token": r["token"]}
        return None

    def step_member(self, m: TeamMember) -> Optional[Dict[str, Any]]:
        c = self._try_claim(m)
        if c is None:
            return None
        t, tok = c["task"], c["token"]
        self.log.accept(t["id"], m.name, tok, {"preconditions_checked": [], "checked_at": self.clock(),
                                               "note": "RoboHarness has no explicit precondition model; checked by its own understanding skills"},
                        lease_s=self.lease_s)
        t0 = self.clock()
        try:
            res = m.harness.run_episode(m.episode_for({"id": t["id"], "task_kind": t["task_kind"], "payload": t.get("payload") or {}}))
        except Exception as e:
            self.log.fail(t["id"], m.name, tok, reason=f"exception: {e!r}"[:300])
            raise
        if res["success"]:
            self.log.complete(t["id"], m.name, tok, outcome={"progress_score": res["progress_score"]}, evidence=[f"roboharness:{res['episode']}"])
        else:
            self.log.fail(t["id"], m.name, tok, reason=f"progress {res['progress_score']:.2f}", evidence=[f"roboharness:{res['episode']}"])
        row = {"task": t["id"], "robot": m.name, "success": res["success"], "progress_score": res["progress_score"],
               "t_start": t0, "t_end": self.clock()}
        with self._lock:
            m.results.append(row); self.done.append(row)
        return row

    def run(self, until_tasks: int, timeout_s: float = 3600.0, threaded: bool = True) -> Dict[str, Any]:
        t0 = self.clock(); stop = threading.Event()

        def loop(m):
            while not stop.is_set() and len(self.done) < until_tasks and self.clock() - t0 < timeout_s:
                if self.step_member(m) is None:
                    time.sleep(self.poll_s)
        if threaded:
            th = [threading.Thread(target=loop, args=(m,), daemon=True) for m in self.members]
            [x.start() for x in th]; [x.join(timeout_s) for x in th]; stop.set()
        else:                                      # deterministic round-robin (tests / single-process sims)
            while len(self.done) < until_tasks and self.clock() - t0 < timeout_s:
                progressed = False
                for m in self.members:
                    progressed |= self.step_member(m) is not None
                if not progressed:
                    break
        wall = max(self.clock() - t0, 1e-9)
        n_ok = sum(r["success"] for r in self.done)
        return {"tasks_done": len(self.done), "tasks_succeeded": n_ok, "throughput_per_min": 60.0 * n_ok / wall,
                "wall_s": wall, "per_robot": {m.name: len(m.results) for m in self.members}, "rows": self.done}
