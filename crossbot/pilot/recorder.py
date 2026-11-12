"""Episode recorder for the pilot: per-tick states/actions (JSON lines per robot), timestamped camera frames written by a
background thread, events, metadata, and a video preview at the end.

Layout of a run directory::

    meta.json                     run config, versions, policy files (sha256), camera intrinsics, gaps
    states/<robot>.jsonl          one line per 50 Hz controller tick: observed state, command, action/targets
    frames/<cam>/<idx>_rgb.png    colour (8-bit RGB)
    frames/<cam>/<idx>_depth.png  depth observation, uint16 mm (0 = invalid), when the camera has depth
    frames/<cam>/<idx>_aligned.png  depth aligned to colour, uint16 mm, when available
    frames/<cam>/<idx>_truth.png  rendered (ideal) depth, uint16 mm, when available
    frames/index.jsonl            cam, idx, sim time, wall time, files, T_world_optical (colour optical frame,
                                  +Z forward, +Y down, world frame, as in crossbot/hal/contract.py)
    lidar/<name>/<idx>.npz        one lidar scan: xyz (N,3) float32 in the sensor frame, t_offset_ns (N,)
    lidar/index.jsonl             name, idx, sim time, T_world_sensor (at fetch; a scan spans up to 0.1 s), stats
    events.jsonl                  gate, release, falls, stops, errors
    summary.json                  metrics (written by the launcher)
    preview.mp4, contact_sheet.jpg
"""
from __future__ import annotations

import hashlib
import json
import os
import queue
import threading
import time
from typing import Callable, Dict, Optional

import numpy as np


def sha256(path) -> Optional[str]:
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)


def dumps(o) -> str:
    return json.dumps(o, default=_json_default, separators=(",", ":"))


class EpisodeRecorder:
    def __init__(self, run_dir: str, meta: dict, max_queue: int = 64):
        import cv2  # noqa: F401  (fail early if the writer cannot encode)
        self.dir = run_dir
        os.makedirs(os.path.join(run_dir, "states"), exist_ok=True)
        os.makedirs(os.path.join(run_dir, "frames"), exist_ok=True)
        self.meta = dict(meta)
        self.meta.setdefault("created_wall", time.time())
        self._states: Dict[str, object] = {}
        self._events = open(os.path.join(run_dir, "events.jsonl"), "a", encoding="utf-8")
        self._index = open(os.path.join(run_dir, "frames", "index.jsonl"), "a", encoding="utf-8")
        self.counts: Dict[str, int] = {}
        self.sinks: Dict[str, Callable] = {}      # cam -> f(cam, sim_t, processed dict, T) on the writer thread (e.g. ROS)
        self.sink_errors = []
        self.dropped: Dict[str, int] = {}
        self.write_errors: list = []
        self._lidx = None
        self._q: "queue.Queue" = queue.Queue(maxsize=max_queue)
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._worker, name="pilot-recorder", daemon=True)
        self._thread.start()
        self.write_meta()

    # ---------------------------------------------------------------- state / events
    def tick(self, robot: str, rec: dict):
        f = self._states.get(robot)
        if f is None:
            f = self._states[robot] = open(os.path.join(self.dir, "states", f"{robot}.jsonl"), "a", encoding="utf-8")
        f.write(dumps(rec) + "\n")

    def event(self, _t: float, _kind: str, **kw):
        """Append an event. Keys in ``kw`` that collide with t / wall / kind are stored as ``<key>_detail``."""
        rec = {"t": round(float(_t), 4), "wall": time.time(), "kind": _kind}
        for k, v in kw.items():
            rec[f"{k}_detail" if k in rec else k] = v
        self._events.write(dumps(rec) + "\n"); self._events.flush()

    # ---------------------------------------------------------------- frames
    def frame(self, cam: str, sim_t: float, payload, T_world_optical=None, process: Optional[Callable] = None,
              sink: Optional[Callable] = None) -> bool:
        """Queue a frame. ``payload`` is a dict with 'rgb' (H,W,3 uint8) and optional 'depth_mm', 'aligned_mm',
        'truth_m', or raw data that ``process`` (run on the writer thread) turns into such a dict. Returns False when the
        queue is full (the frame is dropped and counted, never blocks the simulation)."""
        idx = self.counts.get(cam, 0)
        item = (cam, idx, float(sim_t), time.time(), payload, None if T_world_optical is None else np.asarray(T_world_optical, float), process)
        if sink is not None:
            self.sinks[cam] = sink
        try:
            self._q.put_nowait(item)
        except queue.Full:
            self.dropped[cam] = self.dropped.get(cam, 0) + 1
            return False
        self.counts[cam] = idx + 1
        return True

    def cloud(self, name: str, sim_t: float, arrays: dict, T_world_sensor=None, info: Optional[dict] = None) -> bool:
        """Queue a point cloud (e.g. one lidar scan): ``arrays`` (numpy, sensor frame) go to
        ``lidar/<name>/<idx>.npz`` and one line to ``lidar/index.jsonl`` with sim time, the sensor pose in the world
        and ``info``. Never blocks; returns False when dropped."""
        key = "lidar:" + name
        idx = self.counts.get(key, 0)
        item = ("__cloud__", idx, float(sim_t), time.time(), {"name": name, "arrays": arrays, "info": info or {}},
                None if T_world_sensor is None else np.asarray(T_world_sensor, float), None)
        try:
            self._q.put_nowait(item)
        except queue.Full:
            self.dropped[key] = self.dropped.get(key, 0) + 1
            return False
        self.counts[key] = idx + 1
        return True

    def _write_cloud(self, idx, sim_t, wall_t, payload, T):
        d = os.path.join(self.dir, "lidar", payload["name"])
        os.makedirs(d, exist_ok=True)
        fn = f"{idx:06d}.npz"
        np.savez_compressed(os.path.join(d, fn), **payload["arrays"])
        rec = {"name": payload["name"], "idx": idx, "sim_t": round(sim_t, 4), "wall": wall_t, "file": f"{payload['name']}/{fn}"}
        if T is not None:
            rec["T_world_sensor"] = np.round(T, 6).tolist()
        rec.update(payload["info"])
        with self._lock:
            if self._lidx is None:
                self._lidx = open(os.path.join(self.dir, "lidar", "index.jsonl"), "a", encoding="utf-8")
            self._lidx.write(dumps(rec) + "\n")

    def _worker(self):
        import cv2
        while True:
            item = self._q.get()
            if item is None:
                self._q.task_done(); return
            cam, idx, sim_t, wall_t, payload, T, process = item
            if cam == "__cloud__":
                try:
                    self._write_cloud(idx, sim_t, wall_t, payload, T)
                except Exception as e:
                    if len(self.write_errors) < 20:
                        self.write_errors.append(f"cloud {payload.get('name')}#{idx}: {type(e).__name__}: {e}")
                finally:
                    self._q.task_done()
                continue
            try:
                data = process(payload) if process is not None else payload
                if cam in self.sinks:
                    try:
                        self.sinks[cam](cam, sim_t, data, T)
                    except Exception as e:   # a live consumer must never lose the recording
                        if len(self.sink_errors) < 20:
                            self.sink_errors.append(f"{cam}#{idx}: {type(e).__name__}: {e}")
                d = os.path.join(self.dir, "frames", cam)
                os.makedirs(d, exist_ok=True)
                files = {}
                stem = f"{idx:06d}"
                if data.get("rgb") is not None:
                    fn = f"{stem}_rgb.png"; cv2.imwrite(os.path.join(d, fn), cv2.cvtColor(np.ascontiguousarray(data["rgb"][..., :3]), cv2.COLOR_RGB2BGR)); files["rgb"] = fn
                for k, name in (("depth_mm", "depth"), ("aligned_mm", "aligned")):
                    if data.get(k) is not None:
                        fn = f"{stem}_{name}.png"; cv2.imwrite(os.path.join(d, fn), np.ascontiguousarray(data[k], dtype=np.uint16)); files[name] = fn
                if data.get("truth_m") is not None:
                    z = np.asarray(data["truth_m"], np.float32)
                    mm = np.where(np.isfinite(z) & (z > 0) & (z < 65.0), np.round(z * 1000.0), 0).astype(np.uint16)
                    fn = f"{stem}_truth.png"; cv2.imwrite(os.path.join(d, fn), mm); files["truth"] = fn
                rec = {"cam": cam, "idx": idx, "sim_t": round(sim_t, 4), "wall": wall_t, "files": files}
                if T is not None:
                    rec["T_world_optical"] = np.round(T, 6).tolist()
                with self._lock:
                    self._index.write(dumps(rec) + "\n")
            except Exception as e:  # keep recording; report at the end
                if len(self.write_errors) < 20:
                    self.write_errors.append(f"{cam}#{idx}: {type(e).__name__}: {e}")
            finally:
                self._q.task_done()

    # ---------------------------------------------------------------- close
    def write_meta(self):
        tmp = os.path.join(self.dir, "meta.json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.meta, f, indent=1, default=_json_default)
        os.replace(tmp, os.path.join(self.dir, "meta.json"))

    def close(self, timeout: float = 120.0):
        self._q.put(None)
        self._thread.join(timeout)
        for f in self._states.values():
            f.close()
        self._events.close(); self._index.close()
        if self._lidx is not None:
            self._lidx.close()
        self.meta.update({"frames": dict(self.counts), "frames_dropped": dict(self.dropped), "write_errors": self.write_errors,
                          "closed_wall": time.time()})
        self.write_meta()


def read_index(run_dir: str):
    p = os.path.join(run_dir, "frames", "index.jsonl")
    if not os.path.exists(p):
        return []
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def build_preview(run_dir: str, cams, fps: float = 10.0, tile=(640, 360), out_name="preview.mp4", sheet_name="contact_sheet.jpg") -> dict:
    """Side-by-side video of the given cameras on a common sim-time axis (nearest earlier frame per camera), with the
    sim time burnt in, plus a contact sheet. Depth cameras show their colour image. Returns paths and frame count."""
    import cv2
    idx = read_index(run_dir)
    per = {c: sorted([r for r in idx if r["cam"] == c and "rgb" in r["files"]], key=lambda r: r["sim_t"]) for c in cams}
    per = {c: v for c, v in per.items() if v}
    if not per:
        return {"frames": 0}
    t0 = min(v[0]["sim_t"] for v in per.values()); t1 = max(v[-1]["sim_t"] for v in per.values())
    W, H = tile
    out = os.path.join(run_dir, out_name)
    vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W * len(per), H))
    ptr = {c: 0 for c in per}
    n = 0; sheet = []
    t = t0
    cache = {}
    while t <= t1 + 1e-6:
        tiles = []
        for c, rows in per.items():
            while ptr[c] + 1 < len(rows) and rows[ptr[c] + 1]["sim_t"] <= t:
                ptr[c] += 1
            r = rows[ptr[c]]
            key = (c, r["idx"])
            if key not in cache:
                img = cv2.imread(os.path.join(run_dir, "frames", c, r["files"]["rgb"]))
                cache = {k: v for k, v in cache.items() if k[0] != c}
                cache[key] = cv2.resize(img, (W, H)) if img is not None else np.zeros((H, W, 3), np.uint8)
            im = cache[key].copy()
            cv2.putText(im, f"{c}  t={r['sim_t']:.2f}s", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
            tiles.append(im)
        frame = np.concatenate(tiles, axis=1)
        vw.write(frame); n += 1
        if n % max(1, int(fps * 3)) == 1:
            sheet.append(frame)
        t += 1.0 / fps
    vw.release()
    res = {"video": out, "frames": n, "sim_t0": t0, "sim_t1": t1, "cams": list(per)}
    if sheet:
        sheet = sheet[:12]
        cols = 2 if len(per) > 1 else 3
        rows = [np.concatenate(sheet[i:i + cols] + [np.zeros_like(sheet[0])] * (cols - len(sheet[i:i + cols])), axis=1) for i in range(0, len(sheet), cols)]
        img = np.concatenate(rows, axis=0)
        scale = min(1.0, 2400.0 / img.shape[1])
        img = cv2.resize(img, (int(img.shape[1] * scale), int(img.shape[0] * scale)))
        cv2.imwrite(os.path.join(run_dir, sheet_name), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        res["contact_sheet"] = os.path.join(run_dir, sheet_name)
    return res
