"""1x multi-camera recording for the cafe host (pure Python + OpenCV; no Kit). Same scheme as the Go2 executor
(tools/e2e/go2_customer_executor.py JpegRec/build_videos): frames are captured on the SIMULATION clock into
<rec>/<cam>/<idx>.jpg + index.jsonl, then every camera is resampled onto one sim-time grid and encoded at that rate, so one
second of video is one second of simulation ("_1x" in every file name, the time stamp burned into every frame)."""
from __future__ import annotations
import json, os, queue, shutil, subprocess, sys, threading, time


def ffmpeg_exe() -> str:
    exe = os.environ.get("CROSSBOT_FFMPEG") or shutil.which("ffmpeg")
    if not exe:
        try:
            import imageio_ffmpeg
            exe = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            exe = "ffmpeg"
    return exe


class JpegRec:
    """Non-dropping JPEG writer on a background thread."""

    def __init__(self, d: str):
        import cv2  # noqa: F401  (fail early if OpenCV is missing)
        self.d, self.counts = d, {}
        os.makedirs(d, exist_ok=True)
        self.q: "queue.Queue" = queue.Queue(maxsize=900)
        self.index = open(os.path.join(d, "index.jsonl"), "a", encoding="utf-8")
        self.th = threading.Thread(target=self._w, daemon=True); self.th.start()

    def frame(self, cam: str, sim_t: float, rgb) -> None:
        i = self.counts.get(cam, 0); self.counts[cam] = i + 1
        self.q.put((cam, i, sim_t, rgb))

    def _w(self):
        import cv2
        while True:
            it = self.q.get()
            if it is None:
                break
            cam, i, st, rgb = it
            os.makedirs(os.path.join(self.d, cam), exist_ok=True)
            fn = f"{i:06d}.jpg"
            cv2.imwrite(os.path.join(self.d, cam, fn), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
            self.index.write(json.dumps({"cam": cam, "idx": i, "file": fn, "sim_t": round(st, 4), "wall": round(time.time(), 3)}) + "\n")
            self.index.flush()

    def close(self):
        self.q.put(None); self.th.join(timeout=300); self.index.close()


def build_videos(rec_dir: str, fps: float, tile=(640, 360), order=()) -> dict:
    """Per-camera <cam>_1x.mp4 plus mosaic_1x.mp4 (up to 3x3), sim-time resampled (nearest earlier frame)."""
    import cv2
    import numpy as np
    idx_p = os.path.join(rec_dir, "index.jsonl")
    if not os.path.exists(idx_p):
        return {"frames": 0, "error": "no index.jsonl"}
    per = {}
    for line in open(idx_p, encoding="utf-8"):
        if line.strip():
            r = json.loads(line); per.setdefault(r["cam"], []).append(r)
    for v in per.values():
        v.sort(key=lambda r: r["sim_t"])
    cams = [c for c in order if c in per] + sorted(c for c in per if c not in order)
    if not cams:
        return {"frames": 0}
    t0 = min(per[c][0]["sim_t"] for c in cams); t1 = max(per[c][-1]["sim_t"] for c in cams)
    W, H = tile
    k = 1 if len(cams) == 1 else 2 if len(cams) <= 4 else 3 if len(cams) <= 9 else 4   # e2ediag_8: 10 cameras, a 3x3 grid dropped one
    ff = ffmpeg_exe()

    def writer(path, w, h):
        return subprocess.Popen([ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps),
                                 "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", path], stdin=subprocess.PIPE)
    procs = {c: writer(os.path.join(rec_dir, f"{c}_1x.mp4"), W, H) for c in cams}
    mos = writer(os.path.join(rec_dir, "mosaic_1x.mp4"), k * W, k * H)
    ptr, cache, n, t = {c: 0 for c in cams}, {}, 0, t0
    while t <= t1 + 1e-9:
        tiles = []
        for c in cams:
            rows = per[c]
            while ptr[c] + 1 < len(rows) and rows[ptr[c] + 1]["sim_t"] <= t + 1e-9:
                ptr[c] += 1
            r = rows[ptr[c]]
            if cache.get(c, (None,))[0] != r["idx"]:
                im = cv2.imread(os.path.join(rec_dir, c, r["file"]))
                im = cv2.resize(im, (W, H)) if im is not None else np.zeros((H, W, 3), np.uint8)
                cache[c] = (r["idx"], im)
            im = cache[c][1].copy()
            label = f"{c}  t={t:7.2f}s  1x sim time"
            cv2.putText(im, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(im, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            procs[c].stdin.write(im.tobytes()); tiles.append(im)
        while len(tiles) < k * k:
            tiles.append(np.zeros((H, W, 3), np.uint8))
        grid = np.concatenate([np.concatenate(tiles[i * k:(i + 1) * k], 1) for i in range(k)], 0)
        mos.stdin.write(grid.tobytes())
        n += 1; t = t0 + n / fps
    for p in list(procs.values()) + [mos]:
        p.stdin.close(); p.wait()
    return {"sim_t0": round(t0, 3), "sim_t1": round(t1, 3), "fps": fps, "speed": "1x simulation time", "frames": n,
            "videos": {**{c: os.path.join(rec_dir, f"{c}_1x.mp4") for c in cams}, "mosaic": os.path.join(rec_dir, "mosaic_1x.mp4")},
            "frames_per_cam": {c: len(per[c]) for c in cams}}


MANIFEST = "videos.json"


def _write_manifest(rec_dir: str, d: dict) -> None:
    tmp = os.path.join(rec_dir, MANIFEST + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1, default=str)
    os.replace(tmp, os.path.join(rec_dir, MANIFEST))


def start_encode_outside(rec_dir: str, fps: float, order=(), tile=(640, 360), python: str = None) -> dict:
    """Encode the recorded JPEGs in a separate, detached process so the simulator can close at once (e2ediag_8 F8-7: the encode ran
    inside Kit after the stop and was cut off at 1305 of 2700 s). The child writes <rec>/videos.json: status 'encoding', then 'done'
    (the build_videos result) or 'error'. Returns the spawn receipt; raises if the interpreter cannot be started."""
    py = python or os.environ.get("CROSSBOT_VIDEO_PYTHON") or sys.executable
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
    cmd = [py, "-m", "crossbot.agents.team.core.cafe_record", "--rec", rec_dir, "--fps", str(fps), "--tile", f"{tile[0]}x{tile[1]}"]
    for c in order:
        cmd += ["--order", c]
    # Kit adds extension folders to sys.path at run time, not to the environment: hand the child the folders the recorder's own
    # modules came from so the same interpreter finds OpenCV / numpy outside Kit
    extra = []
    for m in ("cv2", "numpy", "imageio_ffmpeg"):
        mod = sys.modules.get(m)
        if mod is None:
            try:
                mod = __import__(m)
            except Exception:
                continue
        d = os.path.dirname(os.path.dirname(os.path.abspath(getattr(mod, "__file__", "") or "")))
        if d and d not in extra:
            extra.append(d)
    env = dict(os.environ); env["PYTHONPATH"] = os.pathsep.join([root] + extra + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    log = open(os.path.join(rec_dir, "encode.log"), "ab")
    kw = {"creationflags": 0x00000008 | 0x00000200} if os.name == "nt" else {"start_new_session": True}   # DETACHED | NEW_PROCESS_GROUP
    p = subprocess.Popen(cmd, cwd=root, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log, close_fds=True, **kw)
    log.close()
    return {"status": "encoding_outside_simulator", "pid": p.pid, "python": py, "module_paths": extra, "manifest": os.path.join(rec_dir, MANIFEST),
            "log": os.path.join(rec_dir, "encode.log"), "t_wall": round(time.time(), 3)}


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="encode a cafe recording (rec dir with index.jsonl) to 1x sim-time MP4s")
    ap.add_argument("--rec", required=True); ap.add_argument("--fps", type=float, required=True)
    ap.add_argument("--tile", default="640x360"); ap.add_argument("--order", action="append", default=[])
    a = ap.parse_args(argv)
    W, H = (int(v) for v in a.tile.split("x"))
    t0 = time.time()
    _write_manifest(a.rec, {"status": "encoding", "pid": os.getpid(), "t_start": round(t0, 3)})
    try:
        res = build_videos(a.rec, a.fps, tile=(W, H), order=tuple(a.order))
    except Exception as e:
        _write_manifest(a.rec, {"status": "error", "error": f"{type(e).__name__}: {e}", "t_start": round(t0, 3), "t_end": round(time.time(), 3)})
        return 1
    _write_manifest(a.rec, {"status": "done" if res.get("frames") else "error", **res, "t_start": round(t0, 3), "t_end": round(time.time(), 3),
                            "encoded": "outside the simulator"})
    return 0 if res.get("frames") else 1


if __name__ == "__main__":
    sys.exit(main())
