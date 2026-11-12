"""Off-critical-path D435i observation processing for the multi-table collector (collector-throughput fix B).
Pure Python + numpy, no Isaac.

Sync mode (collect.Episode.record, default): for each rig, fetch() the rendered arrays (fast) and then rig.process()
(stereo surrogate + depth->colour alignment, slow, CPU) inside the scheduler round, so every table and the physics
step wait for it. Async mode: record() still fetches on the scheduler thread at the same tick, but hands the arrays to
a single worker thread PER RIG. One FIFO worker per rig keeps that rig's calls in the original order, so the rig's
seeded noise RNG (DepthObservationModel.rng) draws exactly the same stream. AsyncFrameWriter keeps the episode's
steps in order: a step is handed to the real EpisodeWriter only when its frames are ready, with the row values
(t_wall, state, poses, task fields) captured at record time. Back-pressure: at most `max_inflight` frames per rig and
`max_pending` steps per writer; submit/write block (and the blocked time is measured) beyond that. flush() before
close() writes every pending step, so the episode files are complete before the manifest is hashed."""
from __future__ import annotations
import queue, threading, time
from concurrent.futures import Future
from typing import Any, Callable, Dict, List, Optional


class RigWorker:
    """One daemon thread, FIFO. submit() blocks while `max_inflight` jobs are queued or running (back-pressure)."""

    def __init__(self, name: str, max_inflight: int = 3):
        if max_inflight < 1:
            raise ValueError("max_inflight must be >= 1")
        self.name = name; self.max_inflight = int(max_inflight)
        self.sem = threading.BoundedSemaphore(self.max_inflight)
        self.q: "queue.Queue" = queue.Queue()
        self.n = 0; self.busy_s = 0.0; self.blocked_s = 0.0; self.max_seen = 0; self._inflight = 0
        self._lock = threading.Lock()
        self.t = threading.Thread(target=self._run, name=f"rig-{name}", daemon=True); self.t.start()

    def _run(self):
        while True:
            item = self.q.get()
            if item is None:
                return
            fut, fn, args = item
            if fut.set_running_or_notify_cancel():
                t0 = time.perf_counter()
                try:
                    fut.set_result(fn(*args))
                except BaseException as e:          # surfaced to the writer when the step is drained
                    fut.set_exception(e)
                self.busy_s += time.perf_counter() - t0
            with self._lock:
                self._inflight -= 1
            self.sem.release()

    def submit(self, fn: Callable, *args) -> Future:
        t0 = time.perf_counter()
        if not self.sem.acquire(blocking=False):
            self.sem.acquire(); self.blocked_s += time.perf_counter() - t0
        with self._lock:
            self._inflight += 1; self.max_seen = max(self.max_seen, self._inflight)
        fut: Future = Future(); self.n += 1; self.q.put((fut, fn, args))
        return fut

    def close(self, timeout: float = 60.0) -> None:
        self.q.put(None); self.t.join(timeout)

    def stats(self) -> Dict[str, Any]:
        return {"n": self.n, "busy_s": round(self.busy_s, 3), "blocked_s": round(self.blocked_s, 3), "max_inflight_seen": self.max_seen}


def _sync_frame(rg, raw):
    f = rg.process(raw)
    return {"rgb": f["rgb"], "depth_mm": f["depth_mm"], "aligned_mm": f["aligned_mm"]}


class RigWorkers:
    """One RigWorker per rig object (keyed by id). process_frame(rg, raw) is a drop-in for collect._process_frame
    that returns a Future of the same dict."""

    def __init__(self, max_inflight: int = 3, frame_fn: Callable = _sync_frame):
        self.max_inflight = int(max_inflight); self.frame_fn = frame_fn
        self.workers: Dict[int, RigWorker] = {}; self.names: Dict[int, str] = {}

    def register(self, rg, name: str) -> RigWorker:
        w = self.workers.get(id(rg))
        if w is None:
            w = self.workers[id(rg)] = RigWorker(name, self.max_inflight); self.names[id(rg)] = name
        return w

    def process_frame(self, rg, raw) -> Future:
        w = self.workers.get(id(rg)) or self.register(rg, getattr(rg, "path", str(id(rg))))
        return w.submit(self.frame_fn, rg, raw)

    def close(self) -> None:
        for w in self.workers.values():
            w.close()

    def stats(self) -> Dict[str, Any]:
        per = {w.name: w.stats() for w in self.workers.values()}
        return {"rigs": len(per), "frames": sum(s["n"] for s in per.values()), "busy_s": round(sum(s["busy_s"] for s in per.values()), 3),
                "blocked_s": round(sum(s["blocked_s"] for s in per.values()), 3), "max_inflight": self.max_inflight,
                "max_inflight_seen": max([s["max_inflight_seen"] for s in per.values()] or [0])}


def _resolve(frames: Dict[str, Any]) -> Dict[str, Any]:
    return {k: (v.result() if isinstance(v, Future) else v) for k, v in frames.items()}


class AsyncFrameWriter:
    """Wraps an EpisodeWriter. write_step() takes the same arguments; `frames` values may be Futures. Steps are
    forwarded strictly in call order once their frames resolve. close() flushes, then closes the real writer."""

    def __init__(self, writer, max_pending: int = 3):
        if max_pending < 1:
            raise ValueError("max_pending must be >= 1")
        self.w = writer; self.max_pending = int(max_pending)
        self.pending: List[tuple] = []; self.n_in = 0; self.blocked_s = 0.0; self.max_seen = 0; self.closed = False

    @property
    def dir(self):
        return self.w.dir

    @property
    def n(self):
        return self.n_in

    def write_step(self, t_wall, arms, frames, T_world_cam, action=None, t_sensor=None, **extra) -> int:
        if self.closed:
            raise RuntimeError("write_step after close")
        self.pending.append(((t_wall, arms, frames, T_world_cam, action, t_sensor), extra))
        self.n_in += 1; self.max_seen = max(self.max_seen, len(self.pending))
        self._drain(block=False)
        if len(self.pending) > self.max_pending:
            t0 = time.perf_counter()
            while len(self.pending) > self.max_pending:
                self._forward_head(block=True)
            self.blocked_s += time.perf_counter() - t0
            self._drain(block=False)
        return self.n_in - 1

    def _head_ready(self) -> bool:
        return all((not isinstance(v, Future)) or v.done() for v in self.pending[0][0][2].values())

    def _forward_head(self, block: bool) -> bool:
        if not self.pending or (not block and not self._head_ready()):
            return False
        (t_wall, arms, frames, Tc, act, ts), extra = self.pending.pop(0)
        self.w.write_step(t_wall, arms, _resolve(frames), Tc, act, ts, **extra)
        return True

    def _drain(self, block: bool) -> None:
        while self._forward_head(block):
            pass

    def flush(self) -> None:
        t0 = time.perf_counter(); self._drain(block=True); self.blocked_s += time.perf_counter() - t0

    def close(self, *args, **kw):
        self.flush(); self.closed = True
        return self.w.close(*args, **kw)

    def stats(self) -> Dict[str, Any]:
        return {"steps": self.n_in, "blocked_s": round(self.blocked_s, 3), "max_pending_seen": self.max_seen, "max_pending": self.max_pending}
