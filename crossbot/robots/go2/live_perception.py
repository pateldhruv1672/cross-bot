"""Go2 live perception (F6-6 livePerception, Dhruv 2026-11-29 03:32 PT): perception updates memory live and asynchronously.

Pieces, all in the Go2 executor process, none of them in the control loop:
  Sam3Scheduler   the ONE SAM 3 client of this robot (the server serves one client): an owner thread with a priority queue
                  scan > walking safety check / re-anchoring > live check; a queued live request is replaced by a newer frame
                  (latest frame wins), so nothing double-calls or starves. Blocking callers wait on a bounded future.
  PersonTracker   anonymous person tracks from the robot's own detections (head camera SAM 3 masks + aligned depth): position
                  over time, speed, motion (walking / still), posture (seated / standing from depth height while still; a
                  Cosmos-stated posture wins), seat / table candidates under the same rules as the survey fusion.
  ValidationQueue Cosmos questions per new or changed track (is it a person, seated or standing, appearance): bounded, latest
                  crop wins per track, one worker; results come back to the tracker, never block anything.
The camera agent thread itself lives in the controller (it needs its frame slot and body); identity stays with the Go2 team
(crossbot.agents.team.go2.live_identity), which reads the published tracks.
"""
from __future__ import annotations

import heapq
import itertools
import math
import threading
import time
from concurrent.futures import Future
from typing import Any, Callable, Dict, List, Optional

import numpy as np


class Sam3Busy(RuntimeError):
    """A live request was replaced by a newer frame before it ran (nothing measured, not a failure)."""


class Sam3Scheduler:
    PRIO = {"scan": 0, "walk": 1, "anchor": 1, "live": 2}

    def __init__(self, run_call: Callable[[Any, list, bool], Any], name: str = "go2-sam3"):
        self.run_call, self.name = run_call, name
        self.cv = threading.Condition()
        self.queue: List[tuple] = []
        self.seq = itertools.count()
        self.gen, self.closed, self.busy = 0, False, None
        self.stats = {"calls": 0, "by_kind": {}, "superseded": 0, "resets": 0, "errors": 0, "wait_s_max": {}}
        self._start()

    def _start(self):
        self.gen += 1
        g = self.gen
        self.thread = threading.Thread(target=self._loop, args=(g,), daemon=True, name=f"{self.name}-{g}")
        self.thread.start()

    def submit(self, rgb, concepts, kind: str = "scan", retry: bool = True) -> Future:
        fut: Future = Future()
        item = {"rgb": rgb, "concepts": list(concepts), "kind": kind, "retry": retry, "fut": fut, "t": time.time()}
        with self.cv:
            if self.closed:
                fut.set_exception(RuntimeError("SAM 3 scheduler closed")); return fut
            if kind == "live":                        # latest frame wins: an older queued live frame is dropped
                keep = []
                for e in self.queue:
                    if e[2]["kind"] == "live":
                        self.stats["superseded"] += 1
                        if not e[2]["fut"].done():
                            e[2]["fut"].set_exception(Sam3Busy("superseded by a newer frame before SAM 3 ran it"))
                    else:
                        keep.append(e)
                self.queue = keep; heapq.heapify(self.queue)
            heapq.heappush(self.queue, (self.PRIO.get(kind, 1), next(self.seq), item))
            self.cv.notify_all()
        return fut

    def _loop(self, g):
        while True:
            with self.cv:
                while g == self.gen and not self.closed and not self.queue:
                    self.cv.wait(0.5)
                if g != self.gen or self.closed:
                    return
                item = heapq.heappop(self.queue)[2]
                if not item["fut"].set_running_or_notify_cancel():
                    continue
                self.busy = {"kind": item["kind"], "t": time.time(), "fut": item["fut"]}
                w = time.time() - item["t"]
                k = item["kind"]
                self.stats["wait_s_max"][k] = round(max(self.stats["wait_s_max"].get(k, 0.0), w), 3)
            try:
                res, exc = self.run_call(item["rgb"], item["concepts"], item["retry"]), None
            except BaseException as e:                # noqa: BLE001 - handed to the caller's future
                res, exc = None, e
            with self.cv:
                if self.busy is not None and self.busy.get("fut") is item["fut"]:
                    self.busy = None
                self.stats["calls"] += 1
                self.stats["by_kind"][k] = self.stats["by_kind"].get(k, 0) + 1
                if exc is not None:
                    self.stats["errors"] += 1
            if item["fut"].done():                    # failed by a reset meanwhile: the late result is dropped
                continue
            if exc is not None:
                item["fut"].set_exception(exc)
            else:
                item["fut"].set_result(res)
            if g != self.gen:
                return

    def in_flight(self) -> Optional[Dict[str, Any]]:
        b = self.busy
        return None if b is None else {"kind": b["kind"], "age_s": round(time.time() - b["t"], 2)}

    def reset(self, why: str = "") -> Optional[Dict[str, Any]]:
        """A call outlived its deadline: fail it for its caller, start a fresh owner thread (queued requests stay queued). The
        stalled thread ends when its own SAM 3 deadline expires and its result is dropped."""
        with self.cv:
            b, self.busy = self.busy, None
            if b is not None and not b["fut"].done():
                b["fut"].set_exception(RuntimeError(f"SAM 3 scheduler reset ({why}) while this call ran"))
            self.stats["resets"] += 1
            self._start()
            self.cv.notify_all()
        return None if b is None else {"kind": b["kind"], "age_s": round(time.time() - b["t"], 2)}

    def close(self):
        with self.cv:
            self.closed = True
            for e in self.queue:
                if not e[2]["fut"].done():
                    e[2]["fut"].set_exception(RuntimeError("SAM 3 scheduler closed"))
            self.queue = []
            self.cv.notify_all()


def assign_table(xy, prior, tabs, pos_std=None, own_sigma=None, sigma_limit=None):
    """Table for a person at xy, the survey-fusion rule (fuse, e2ediag_4 F4-4 / coordinator F3a-4): the nearest OBSERVED table
    within 1.3 m (id from the map) unless another table is within 2 std; else, only when own sigma is within the walk limit,
    the table of the nearest mapped seat (layout prior, < 1.0 m) unless another table's seat is within 2 std.
    tabs: [{"xy": np.array, "mapped_id": str|None}]. Returns (table or None, source text, nearest seat dict, seat dist)."""
    xy = np.asarray(xy, float)[:2]
    seat, sd = prior.nearest_seat(xy)
    s2 = 2.0 * float(pos_std if pos_std is not None else 0.25)
    ot = min(tabs, key=lambda t: float(np.linalg.norm(np.asarray(t["xy"]) - xy))) if tabs else None
    if ot is not None and np.linalg.norm(np.asarray(ot["xy"]) - xy) < 1.3 and ot["mapped_id"]:
        table, tsrc = ot["mapped_id"], "observed table (SAM 3 + depth) %.2f m away, id from the map" % float(np.linalg.norm(np.asarray(ot["xy"]) - xy))
        dmap = {k: float(np.linalg.norm(v["centre"] - np.asarray(ot["xy"]))) for k, v in prior.tables.items()}
        rivals = sorted(k for k, v in dmap.items() if k != table and v <= dmap.get(table, 0.0) + s2)
        if rivals:
            table, tsrc = None, (f"ambiguous under pose uncertainty (2 std = {s2:.2f} m): the observed table's map id could be "
                                 f"{ot['mapped_id']} or {', '.join(rivals)}; no table assigned")
    elif sigma_limit is not None and (own_sigma is None or own_sigma > sigma_limit):
        table = None
        tsrc = (f"no table observed in this frame and own sigma {'unknown' if own_sigma is None else f'{own_sigma:.2f} m'} > {sigma_limit:.2f} m: the layout-prior seat "
                f"table ({seat['table']}, nearest seat {sd:.2f} m) is not used")
    else:
        per_table = {}
        for s_ in prior.seats:
            d_ = float(np.linalg.norm(s_["pos"] - xy))
            per_table[s_["table"]] = min(per_table.get(s_["table"], 9e9), d_)
        table = seat["table"] if sd < 1.0 else None
        tsrc = "layout prior: table of the nearest mapped seat (%.2f m); no observed table near" % sd
        rivals = sorted(k for k, v in per_table.items() if table is not None and k != table and v <= sd + s2)
        if rivals:
            tsrc = (f"ambiguous under pose uncertainty (2 std = {s2:.2f} m): nearest mapped seat {seat['id']} ({table}, {sd:.2f} m), "
                    f"but a seat of {', '.join(rivals)} is within {sd + s2:.2f} m; no table assigned")
            table = None
    return table, tsrc, seat, sd


class PersonTracker:
    """Anonymous person tracks from this robot's own detections. Single-threaded: the controller's control step owns it."""

    def __init__(self, gate_m: float = 0.7, max_speed: float = 1.5, walk_speed: float = 0.30, still_speed: float = 0.12,
                 seated_ztop: float = 1.45, window_s: float = 1.5, keep_s: float = 120.0, move_pub_m: float = 0.4):
        self.gate_m, self.max_speed, self.walk_speed, self.still_speed = gate_m, max_speed, walk_speed, still_speed
        self.seated_ztop, self.window_s, self.keep_s, self.move_pub_m = seated_ztop, window_s, keep_s, move_pub_m
        # a track is 'consistent' after consistent_n sightings over consistent_span_s sim s; reaching it publishes a new version
        # (the team's live identity may promote on it before Cosmos answers)
        self.consistent_n, self.consistent_span_s = 3, 2.0
        self.tracks: Dict[str, Dict[str, Any]] = {}
        self.n = 0
        # track ids are unique across executor restarts (the team's identity state is keyed by them): <session>-<n>
        self.session = format(time.time_ns() // 1_000_000 % (36 ** 6), "x")
        self.last_ids: List[str] = []

    def _new(self, d, sim_t, source):
        self.n += 1
        tid = f"t{self.session}-{self.n}"
        tr = {"track_id": tid, "xy": [float(d["xy"][0]), float(d["xy"][1])], "hist": [(float(sim_t), float(d["xy"][0]), float(d["xy"][1]))],
              "t_first": float(sim_t), "t_last": float(sim_t), "n_obs": 1, "z_tops": [], "speed": 0.0, "motion": "unknown",
              "posture": "unknown", "posture_source": None, "validation": {"state": "pending"}, "version": 1, "pub_xy": None,
              "sources": {source}, "score_max": float(d.get("score") or 0.0), "range_m": d.get("range_m"), "walked": False,
              "walk_from": None, "crop_t": None}
        self.tracks[tid] = tr
        return tr

    def update(self, dets, sim_t: float, source: str) -> List[str]:
        """dets: [{"xy", "z_top"?, "clipped_top"?, "score"?, "range_m"?}] seen in one frame at sim_t. Returns ids of tracks whose
        published state changed (new, moved > move_pub_m, motion / posture changed)."""
        sim_t = float(sim_t)
        dets = [d for d in dets or [] if d.get("xy") is not None]
        live = [t for t in self.tracks.values() if not t.get("lost")]
        pairs = []
        for i, d in enumerate(dets):
            for t in live:
                dt = max(0.0, min(2.0, abs(sim_t - t["t_last"])))
                dd = math.dist(d["xy"][:2], t["xy"])
                if dd <= self.gate_m + self.max_speed * dt:
                    pairs.append((dd, i, t["track_id"]))
        pairs.sort()
        used_d, used_t, assign = set(), set(), {}
        for dd, i, tid in pairs:
            if i in used_d or tid in used_t:
                continue
            used_d.add(i); used_t.add(tid); assign[i] = tid
        changed, self.last_ids = [], []
        for i, d in enumerate(dets):
            if i in assign:
                tr = self.tracks[assign[i]]
                tr["n_obs"] += 1; tr["sources"].add(source)
                tr["score_max"] = max(tr["score_max"], float(d.get("score") or 0.0))
                tr["hist"].append((sim_t, float(d["xy"][0]), float(d["xy"][1]))); tr["hist"].sort()
                tr["hist"] = tr["hist"][-40:]
                if sim_t >= tr["t_last"]:                     # an older frame (a scan's) never moves the latest position
                    tr["xy"] = [float(d["xy"][0]), float(d["xy"][1])]; tr["t_last"] = sim_t
                tr["t_first"] = min(tr["t_first"], sim_t)
            else:
                tr = self._new(d, sim_t, source)
            if d.get("z_top") is not None and not d.get("clipped_top"):
                tr["z_hist"] = (tr.get("z_hist", []) + [(sim_t, float(d["z_top"]))])[-20:]
                # posture uses the depth height of the last 2 s only (a person who walked in and sat down is not 'standing')
                tr["z_tops"] = [z for (tz, z) in tr["z_hist"] if tr["t_last"] - tz <= 2.0]
            if d.get("range_m") is not None:
                tr["range_m"] = d.get("range_m")
            self.last_ids.append(tr["track_id"])
            if self._refresh(tr) or i not in assign:
                changed.append(tr["track_id"])
        return changed

    def _refresh(self, tr) -> bool:
        """Speed over the last window_s, motion, posture; True when the published state changed (version bumped)."""
        h = [p for p in tr["hist"] if tr["t_last"] - p[0] <= self.window_s * 2]
        old = (tr["motion"], tr["posture"])
        if len(h) >= 2 and h[-1][0] - h[0][0] >= 0.5 * self.window_s:
            tr["speed"] = round(math.dist(h[-1][1:], h[0][1:]) / max(1e-3, h[-1][0] - h[0][0]), 3)
            tr["motion"] = "walking" if tr["speed"] > self.walk_speed else ("still" if tr["speed"] < self.still_speed else tr["motion"])
        if tr["motion"] == "walking" and not tr["walked"]:
            tr["walked"], tr["walk_from"] = True, [round(h[0][1], 2), round(h[0][2], 2), round(h[0][0], 2)] if h else None
        v = tr["validation"]
        if tr["motion"] == "walking":
            tr["posture"], tr["posture_source"] = "walking", "camera track speed %.2f m/s" % tr["speed"]
        elif v.get("state") == "confirmed" and v.get("posture") in ("sitting", "standing"):
            tr["posture"], tr["posture_source"] = v["posture"], "Cosmos validation (stated posture)"
        elif tr["motion"] == "still" and tr["z_tops"]:
            tr["posture"] = "sitting" if max(tr["z_tops"]) < self.seated_ztop else "standing"
            tr["posture_source"] = "depth height (z_top < %.2f m = sitting) while still" % self.seated_ztop
        consistent = tr["n_obs"] >= self.consistent_n and tr["t_last"] - tr["t_first"] >= self.consistent_span_s
        newly_consistent = consistent and not tr.get("consistent")
        tr["consistent"] = consistent
        moved = tr["pub_xy"] is None or math.dist(tr["pub_xy"], tr["xy"]) > self.move_pub_m
        if moved or (tr["motion"], tr["posture"]) != old or newly_consistent:
            tr["version"] += 1; tr["pub_xy"] = list(tr["xy"])
            return True
        return False

    def apply_validation(self, tid: str, res: Dict[str, Any], sim_t: float) -> bool:
        tr = self.tracks.get(tid)
        if tr is None:
            return False
        tr["validation"] = {**res, "t_sim": float(sim_t)}
        self._refresh(tr)
        tr["version"] += 1
        return True

    def prune(self, sim_t: float) -> List[str]:
        gone = [k for k, t in self.tracks.items() if sim_t - t["t_last"] > self.keep_s]
        for k in gone:
            self.tracks.pop(k, None)
        return gone

    def publish(self, annotate: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
        out = []
        for t in self.tracks.values():
            v = t["validation"]
            row = {"track_id": t["track_id"], "version": t["version"], "xy": [round(t["xy"][0], 3), round(t["xy"][1], 3)],
                   "t_sim_first": round(t["t_first"], 2), "t_sim_last": round(t["t_last"], 2), "n_obs": t["n_obs"],
                   "speed": t["speed"], "motion": t["motion"], "posture": t["posture"], "posture_source": t["posture_source"],
                   "z_top_max": round(max(t["z_tops"]), 2) if t["z_tops"] else None, "walked": t["walked"], "walk_from": t["walk_from"],
                   "consistent": bool(t.get("consistent")),
                   "validation": {k: v.get(k) for k in ("state", "posture", "appearance", "why", "t_sim", "model") if v.get(k) is not None},
                   "sources": sorted(t["sources"]), "range_m": t.get("range_m")}
            if annotate is not None:
                row.update(annotate(row))
            out.append(row)
        return out


class ValidationQueue:
    """Cosmos validation per track: bounded (max_tracks), latest crop wins per track, one job at a time on its own worker.
    submit_fn(crop) -> Future; done results are drained by the control step (no blocking)."""

    def __init__(self, submit_fn: Callable[[Any], Future], max_tracks: int = 4, min_gap_s: float = 8.0):
        self.submit_fn, self.max_tracks, self.min_gap_s = submit_fn, max_tracks, min_gap_s
        self.pending: Dict[str, Dict[str, Any]] = {}
        self.inflight: Optional[Dict[str, Any]] = None
        self.last_req: Dict[str, float] = {}
        self.stats = {"requested": 0, "replaced": 0, "dropped_full": 0, "done": 0, "errors": 0}

    def want(self, tid: str, crop, sim_t: float, why: str, force: bool = False) -> bool:
        if crop is None:
            return False
        if not force and sim_t - self.last_req.get(tid, -1e9) < self.min_gap_s:
            return False
        if tid in self.pending:
            self.stats["replaced"] += 1
        elif len(self.pending) >= self.max_tracks:
            old = min(self.pending, key=lambda k: self.pending[k]["sim_t"])
            self.pending.pop(old); self.stats["dropped_full"] += 1
        self.pending[tid] = {"crop": crop, "sim_t": float(sim_t), "why": why}
        self.last_req[tid] = float(sim_t); self.stats["requested"] += 1
        return True

    def pump(self) -> List[tuple]:
        """Collect a finished job and start the next one. Returns [(tid, result dict, frame sim_t)]."""
        out = []
        if self.inflight is not None and self.inflight["fut"].done():
            j, self.inflight = self.inflight, None
            try:
                r = j["fut"].result()
                self.stats["done"] += 1
            except Exception as e:
                r = {"state": "error", "why": f"{type(e).__name__}: {e}"[:160]}; self.stats["errors"] += 1
            r["wall_s"] = round(time.time() - j["t"], 2)
            out.append((j["tid"], r, j["sim_t"]))
        if self.inflight is None and self.pending:
            tid = min(self.pending, key=lambda k: self.pending[k]["sim_t"])
            req = self.pending.pop(tid)
            self.inflight = {"tid": tid, "sim_t": req["sim_t"], "t": time.time(), "fut": self.submit_fn(req["crop"])}
        return out
