"""One episode writer for the twin and the real bench, plus a validator.

Layout (same as sim_node's v0 recorder, extended):
  meta.json                       schema, source (sim|real), robot, per-camera intrinsics/serials, calibration id, ...
  steps.jsonl                     one row per step: time, per-arm state (SI), T_world_cam per camera, action, extra
  frames/NNNNNN.npz               <cam>_rgb uint8 HxWx3, <cam>_depth_mm uint16 (depth optical), <cam>_aligned_mm uint16 (colour)
  manifest.json                   SHA-256 + size per file, outcome
validate_episode() also accepts the existing sim v0 episodes (meta has frame_format, no schema).
"""
from __future__ import annotations
import hashlib, json, os, queue, threading, time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
from .contract import SCHEMA, REQUIRED_META, XARM7_LIMITS_RAD, is_rigid


def _json(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    raise TypeError(type(o))


class EpisodeWriter:
    def __init__(self, root: str, name: str, meta: Dict[str, Any], compress: bool = True):
        self.dir = Path(root) / name
        (self.dir / "frames").mkdir(parents=True, exist_ok=False)
        self.meta = {"schema": SCHEMA, "episode": name, "created": datetime.now(timezone.utc).isoformat(), **meta}
        missing = [k for k in REQUIRED_META if k not in self.meta]
        if missing:
            raise ValueError(f"meta missing {missing}")
        (self.dir / "meta.json").write_text(json.dumps(self.meta, indent=1, default=_json))
        self.rows = open(self.dir / "steps.jsonl", "w")
        self.n, self.err, self.compress = 0, None, compress
        self.q: "queue.Queue" = queue.Queue(maxsize=16)
        self.t = threading.Thread(target=self._writer, daemon=True); self.t.start()

    def _writer(self):
        while True:
            item = self.q.get()
            if item is None:
                return
            idx, arrays = item
            try:
                (np.savez_compressed if self.compress else np.savez)(self.dir / "frames" / f"{idx:06d}.npz", **arrays)
            except Exception as e:      # recorded in the manifest, never silently dropped
                self.err = repr(e)

    def write_step(self, t_wall: float, arms: Dict[str, Dict[str, Any]], frames: Dict[str, Dict[str, np.ndarray]],
                   T_world_cam: Dict[str, Any], action: Optional[Dict[str, Any]] = None, t_sensor: Optional[Dict[str, float]] = None,
                   **extra) -> int:
        arrays = {}
        for cam, f in frames.items():
            arrays[f"{cam}_rgb"] = f["rgb"]; arrays[f"{cam}_depth_mm"] = f["depth_mm"]; arrays[f"{cam}_aligned_mm"] = f["aligned_mm"]
        self.q.put((self.n, arrays))
        row = {"i": self.n, "t_wall": t_wall, "t_sensor": t_sensor or {}, "arms": arms,
               "T_world_cam": {c: np.asarray(T).tolist() for c, T in T_world_cam.items()}, "action": action, **extra}
        self.rows.write(json.dumps(row, default=_json) + "\n")
        self.n += 1
        return self.n - 1

    def close(self, outcome: str, success: Optional[bool] = None, failure_mode: Optional[str] = None, notes: str = "",
              extra_manifest: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        self.q.put(None); self.t.join(); self.rows.close()
        files = sorted(p for p in self.dir.rglob("*") if p.is_file() and p.name != "manifest.json")
        man = {"schema": SCHEMA, "episode": self.meta["episode"], "frames": self.n, "writer_error": self.err, "outcome": outcome,
               "success": success, "failure_mode": failure_mode, "notes": notes,
               "files": {str(p.relative_to(self.dir)).replace("\\", "/"): {"bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in files}}
        man["total_bytes"] = sum(v["bytes"] for v in man["files"].values())
        for k, v in (extra_manifest or {}).items():     # e.g. "serving" (post-release lid verification, docs/DATASETS.md)
            if k not in man:
                man[k] = v
        (self.dir / "manifest.json").write_text(json.dumps(man, indent=1, default=_json))
        return man


def validate_episode(path: str, check_hashes: bool = True, max_frames: int = 50) -> Dict[str, Any]:
    """Structural check of an episode (v1 or sim v0). Errors make it unusable for training; warnings need a look."""
    d = Path(path); errors: List[str] = []; warns: List[str] = []
    meta = json.loads((d / "meta.json").read_text())
    rows = [json.loads(l) for l in (d / "steps.jsonl").read_text().splitlines() if l.strip()]
    v1 = meta.get("schema") == SCHEMA
    version = "v1" if v1 else ("sim-v0" if "frame_format" in meta else "unknown")
    if version == "unknown":
        errors.append("unrecognised episode format")
    if v1:
        for k in REQUIRED_META:
            if k not in meta:
                errors.append(f"meta missing {k}")
        cams = list(meta.get("cameras", {}))
        for c, cm in meta.get("cameras", {}).items():
            if "K_color" not in cm:
                errors.append(f"camera {c}: no colour intrinsics")
        if meta.get("calibration_id") in (None, "", "none"):
            warns.append("no calibration id: camera poses are not calibrated")
    else:
        cams = sorted(rows[0]["T_world_cam"]) if rows else []
        warns.append("sim v0 episode: gripper not normalized, no TCP pose; upgrade with the converter")
    frames = sorted((d / "frames").glob("*.npz"))
    if len(frames) != len(rows):
        errors.append(f"{len(rows)} steps but {len(frames)} frame files")
    t_key = "t_wall" if v1 else "wall_time"
    ts = [r.get(t_key) for r in rows]
    if any(t is None for t in ts) or any(b <= a for a, b in zip(ts, ts[1:])):
        errors.append("timestamps missing or not strictly increasing")
    elif len(ts) > 2:
        dt = np.diff(ts)
        if dt.max() > 3 * np.median(dt):
            warns.append(f"step interval jitter: median {np.median(dt) * 1000:.0f} ms, max {dt.max() * 1000:.0f} ms")
    for r in rows[:: max(1, len(rows) // 20) or 1]:
        for c, T in r.get("T_world_cam", {}).items():
            T = T.get("color") if isinstance(T, dict) else T
            if not is_rigid(T):
                errors.append(f"step {r['i']} camera {c}: pose is not a rigid transform"); break
        if v1:
            for arm, s in r.get("arms", {}).items():
                q = np.asarray(s.get("q", []), float)
                if q.shape != (7,):
                    errors.append(f"step {r['i']} arm {arm}: q must have 7 joints"); continue
                if np.any(q < XARM7_LIMITS_RAD[:, 0] - 1e-3) or np.any(q > XARM7_LIMITS_RAD[:, 1] + 1e-3):
                    warns.append(f"step {r['i']} arm {arm}: joint outside limits")
                g = s.get("gripper")
                if g is None or not 0.0 <= g <= 1.0:
                    errors.append(f"step {r['i']} arm {arm}: gripper must be normalized 0..1")
    for fpath in frames[:: max(1, len(frames) // max_frames) or 1]:
        try:
            z = np.load(fpath); _ = z.files
        except Exception as ex:
            errors.append(f"{fpath.name}: unreadable ({type(ex).__name__})"); break
        for c in cams:
            for suf, dt_, nd in (("rgb", np.uint8, 3), ("depth_mm", np.uint16, 2), ("aligned_mm", np.uint16, 2)):
                k = f"{c}_{suf}"
                if k not in z.files:
                    errors.append(f"{fpath.name}: missing {k}"); continue
                try:
                    arr = z[k]
                except Exception as ex:
                    errors.append(f"{fpath.name}: {k} unreadable ({type(ex).__name__})"); continue
                if arr.dtype != dt_ or arr.ndim != nd:
                    errors.append(f"{fpath.name}: {k} has {arr.dtype} {arr.shape}")
        if errors:
            break
    if check_hashes and (d / "manifest.json").exists():
        man = json.loads((d / "manifest.json").read_text())
        for rel, info in man.get("files", {}).items():
            p = d / rel
            if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != info["sha256"]:
                errors.append(f"checksum mismatch: {rel}"); break
        if man.get("writer_error"):
            errors.append(f"writer error: {man['writer_error']}")
    elif check_hashes:
        warns.append("no manifest")
    return {"ok": not errors, "version": version, "steps": len(rows), "cameras": cams, "errors": errors, "warnings": warns}
