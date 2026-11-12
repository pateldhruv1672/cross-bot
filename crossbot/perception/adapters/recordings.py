"""Adapters for recorded data (owned by other workstreams; read only).

* crossbot-pilot/v1 runs (crossbot/pilot/recorder.py, laptop runs/pilot/<run>): frames/index.jsonl with
  T_world_optical per frame, frames/<cam>/<idx>_{rgb,aligned}.png (aligned uint16 mm). The pilot computes the head
  pose from link transforms at fetch time while the rendered image can lag a frame (docs: liveStream knownIssue), so
  each frame gets a conservative pose_sigma from the pose change to its neighbours and the quality flag
  "pose_at_fetch_time". Scene cameras are RGB only (external, not robot sensors).
* crossbot/hal episodes (sim_bridge/datasets/raw/<ep>): frames/<i>.npz with <cam>_rgb / <cam>_aligned_mm,
  steps.jsonl T_world_cam[cam]["color"]; sim_node.py stores the RENDER-TIME pose (HIST[-1-render_lag]), so the pose
  stamp equals the capture stamp.
* crossbot-episode/v1 datagen episodes (multitable collector, ~/Dhruv/data/multitable/<run>/batch_*/<episode>):
  frames/<i>.npz with <cam>_rgb / <cam>_aligned_mm, steps.jsonl T_world_cam[cam] (colour optical frame at t_sim),
  meta.json cameras[cam].K_color. object_pose / lid pose in steps.jsonl are simulator truth and are NOT read here
  (tools/experiments/e3_recorded.py reads them for scoring only).
truth.png / simulator object poses are deliberately not read here (tools/perception/eval_recorded.py only)."""
from __future__ import annotations

import json
import os
from typing import Iterator, List, Optional

import numpy as np

from ..types import CameraIntrinsics, DepthModel, RGBDFrame

ROBOT_OF = {"g1_head_d435i": "g1", "go2_front_d435i": "go2", "left_wrist": "xarm_bimanual", "right_wrist": "xarm_bimanual",
            "bird_eye": "xarm_bimanual"}


def _imread(path, flags=None):
    import cv2
    return cv2.imread(path, cv2.IMREAD_UNCHANGED if flags is None else flags)


def _pose_sigma(Ts: List[np.ndarray], i: int, lever_m: float = 1.5) -> float:
    """Half the larger pose change to a neighbour (translation + rotation x lever arm): bounds a one-frame lag."""
    best = 0.0
    for j in (i - 1, i + 1):
        if 0 <= j < len(Ts):
            A, B = Ts[i], Ts[j]
            dt = float(np.linalg.norm(A[:3, 3] - B[:3, 3]))
            ang = float(np.arccos(np.clip((np.trace(A[:3, :3].T @ B[:3, :3]) - 1) / 2, -1, 1)))
            best = max(best, 0.5 * (dt + ang * lever_m))
    return best


def read_pilot_index(run_dir: str):
    rows = []
    with open(os.path.join(run_dir, "frames", "index.jsonl"), encoding="utf-8") as f:
        for l in f:
            if l.strip():
                rows.append(json.loads(l))
    return rows


def iter_pilot_frames(run_dir: str, cam: str, robot_id: Optional[str] = None, stride: int = 1,
                      depth_model: Optional[DepthModel] = None, require_files: bool = True) -> Iterator[RGBDFrame]:
    meta = json.load(open(os.path.join(run_dir, "meta.json"), encoding="utf-8"))
    cmeta = meta["cameras"][cam]
    Kd = cmeta["K"].get("color", cmeta["K"])
    rows = sorted([r for r in read_pilot_index(run_dir) if r["cam"] == cam and "T_world_optical" in r], key=lambda r: r["idx"])
    Ts = [np.asarray(r["T_world_optical"], float) for r in rows]
    is_scene = cam.startswith("scene_")
    rid = robot_id or ("external_scene_camera" if is_scene else ROBOT_OF.get(cam, cam.split("_")[0]))
    for i, r in enumerate(rows):
        if r["idx"] % stride:
            continue
        d = os.path.join(run_dir, "frames", cam)
        rgb_p = os.path.join(d, r["files"].get("rgb", ""))
        if not os.path.exists(rgb_p):
            if require_files:
                continue
        bgr = _imread(rgb_p)
        if bgr is None:
            continue
        rgb = bgr[..., :3][..., ::-1].copy()
        H, W = rgb.shape[:2]
        K = CameraIntrinsics.from_dict(Kd, W, H)
        depth = None; dpath = ""
        if "aligned" in r["files"]:
            dpath = os.path.join(d, r["files"]["aligned"])
            dm = _imread(dpath)
            depth = None if dm is None else dm.astype(np.float32) / 1000.0
        yield RGBDFrame(robot_id=rid, sensor_id=cam, stamp_s=float(r["sim_t"]), clock="sim", rgb=rgb, depth_m=depth,
                        intrinsics=K, T_map_optical=Ts[i], pose_stamp_s=float(r["sim_t"]), map_frame="world",
                        optical_frame=f"{cam}_color_optical_frame", depth_stamp_s=float(r["sim_t"]) if depth is not None else None,
                        depth_model=depth_model or DepthModel(),
                        pose_sigma_m=0.0 if is_scene else _pose_sigma(Ts, i),
                        source={"kind": "crossbot-pilot/v1", "run": os.path.basename(run_dir.rstrip("/")), "idx": r["idx"],
                                "rgb_path": rgb_p, "depth_path": dpath, "pose_source": "fixed external camera" if is_scene else "pose_at_fetch_time", "wall": r.get("wall"),
                                "git_head": meta.get("git_head")})


def iter_hal_frames(ep_dir: str, cams=("left_wrist", "right_wrist", "bird_eye"), stride: int = 1,
                    depth_model: Optional[DepthModel] = None, robot_id: str = "xarm_bimanual") -> Iterator[List[RGBDFrame]]:
    """Yields, per step, the list of frames of all cams (same capture instant)."""
    meta = json.load(open(os.path.join(ep_dir, "meta.json"), encoding="utf-8"))
    H, W = meta["image_size"]
    K = CameraIntrinsics.from_dict(meta["intrinsics"]["color"], W, H)
    with open(os.path.join(ep_dir, "steps.jsonl"), encoding="utf-8") as f:
        steps = [json.loads(l) for l in f if l.strip()]
    for s in steps:
        i = int(s["i"])
        if i % stride:
            continue
        p = os.path.join(ep_dir, "frames", f"{i:06d}.npz")
        if not os.path.exists(p):
            continue
        z = np.load(p)
        out = []
        for c in cams:
            if f"{c}_rgb" not in z.files:
                continue
            depth = z[f"{c}_aligned_mm"].astype(np.float32) / 1000.0 if f"{c}_aligned_mm" in z.files else None
            out.append(RGBDFrame(robot_id=robot_id, sensor_id=c, stamp_s=float(s["sim_time"]), clock="sim", rgb=z[f"{c}_rgb"],
                                 depth_m=depth, intrinsics=K, T_map_optical=np.asarray(s["T_world_cam"][c]["color"], float),
                                 pose_stamp_s=float(s["sim_time"]), map_frame="world", optical_frame=f"{c}_color_optical_frame",
                                 depth_stamp_s=float(s["sim_time"]), depth_model=depth_model or DepthModel(),
                                 source={"kind": "crossbot/hal episode", "episode": meta.get("episode"), "idx": i,
                                         "rgb_path": p + f"::{c}_rgb", "depth_path": p + f"::{c}_aligned_mm",
                                         "pose_source": "render-time pose (sim_node HIST[-1-render_lag])", "git": meta.get("git"),
                                         "wall": s.get("wall_time")}))
        yield out


def iter_episode_frames(ep_dir: str, cams=("left_wrist", "right_wrist", "bird_eye"), stride: int = 1,
                        depth_model: Optional[DepthModel] = None, robot_id: str = "xarm_bimanual",
                        pose_sigma_m: float = 0.002) -> Iterator[List[RGBDFrame]]:
    """crossbot-episode/v1 (datagen multitable collector). Yields, per kept step, the frames of all cams (one capture
    instant, stamp = t_sim). Only sensor data and camera poses are read; simulator object poses are not."""
    meta = json.load(open(os.path.join(ep_dir, "meta.json"), encoding="utf-8"))
    with open(os.path.join(ep_dir, "steps.jsonl"), encoding="utf-8") as f:
        steps = [json.loads(l) for l in f if l.strip()]
    for s in steps:
        i = int(s["i"])
        if i % stride or not s.get("T_world_cam"):
            continue
        p = os.path.join(ep_dir, "frames", f"{i:06d}.npz")
        if not os.path.exists(p):
            continue
        z = np.load(p)
        out = []
        for c in cams:
            if f"{c}_rgb" not in z.files or c not in s["T_world_cam"]:
                continue
            W, H = meta["cameras"][c]["size"]
            K = CameraIntrinsics.from_dict(meta["cameras"][c]["K_color"], W, H)
            depth = z[f"{c}_aligned_mm"].astype(np.float32) / 1000.0 if f"{c}_aligned_mm" in z.files else None
            t = float(s["t_sim"])
            out.append(RGBDFrame(robot_id=robot_id, sensor_id=c, stamp_s=t, clock="sim", rgb=z[f"{c}_rgb"], depth_m=depth,
                                 intrinsics=K, T_map_optical=np.asarray(s["T_world_cam"][c], float), pose_stamp_s=t,
                                 map_frame="world", optical_frame=f"{c}_color_optical_frame", depth_stamp_s=t,
                                 depth_model=depth_model or DepthModel(), pose_sigma_m=pose_sigma_m,
                                 source={"kind": "crossbot-episode/v1", "episode": meta.get("episode"), "idx": i,
                                         "rgb_path": p + f"::{c}_rgb", "depth_path": p + f"::{c}_aligned_mm",
                                         "pose_source": "T_world_cam at t_sim (collector)", "wall": s.get("t_wall")}))
        yield out
