"""Station perception for the coffee chain in perceived-input mode: turns one robot's own RGB-D frames into the goals the
scripted cuRobo skills need. Fixed fixtures (machine, handover coaster, tray) come from ArUco tags (fiducials.py, plane
solve); the cup comes from SAM 3 masks + colour-aligned depth (manip.py cylinder fit). Nothing here reads simulator
state; the caller scores against truth separately."""
from __future__ import annotations
import math
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence
import numpy as np
from .types import CameraIntrinsics, RGBDFrame, FrameRejected
from . import manip as M

CUP_CONCEPTS = ("paper coffee cup",)
KEY_FILE = Path.home() / ".config/crossbot/sam3_server.key"


def sam3_client(port: int = 18741, timeout_s: float = 30.0):
    """Client of the shared SAM 3 server (key from the environment or the owner-only key file)."""
    from .sam3_client import Sam3Client
    key = os.environ.get("SAM3_SERVER_KEY") or (KEY_FILE.read_text().strip() if KEY_FILE.exists() else "")
    return Sam3Client(port, key=key, timeout_s=timeout_s)


def rgbd_frame(fr: Dict, robot_id: str, sensor_id: str, stamp_s: float) -> RGBDFrame:
    """fr = {rgb, depth_mm (colour-aligned, 0 invalid), K (3x3 colour), T_world_cam (colour optical)}."""
    K = np.asarray(fr["K"], float); h, w = fr["rgb"].shape[:2]
    d = np.asarray(fr["depth_mm"], np.float32) / 1000.0
    return RGBDFrame(robot_id=robot_id, sensor_id=sensor_id, stamp_s=float(stamp_s), clock="sim", rgb=np.asarray(fr["rgb"], np.uint8),
                     depth_m=d, intrinsics=CameraIntrinsics(K[0, 0], K[1, 1], K[0, 2], K[1, 2], w, h),
                     T_map_optical=np.asarray(fr["T_world_cam"], float), pose_stamp_s=float(stamp_s), depth_stamp_s=float(stamp_s),
                     optical_frame=sensor_id + "_color_optical_frame")


def cup_candidates(seg, frame: RGBDFrame, concepts: Sequence[str] = CUP_CONCEPTS, min_score: float = 0.4,
                   r_bounds=(0.025, 0.05)) -> List[Dict]:
    """Every SAM 3 cup mask with a valid upright-cylinder depth fit, best score first. Each: xy (axis), rim_z, radius,
    visible height, score, sigma_xy_m (1-sigma, from the pose covariance), n_points, box."""
    cfg = M.EstimatorConfig(r_bounds_m=tuple(r_bounds))
    out = []
    for d in seg.segment(frame.rgb, list(concepts)):
        if d.score < min_score:
            continue
        try:
            o = M.estimate_pose(frame, d.mask, d.concept, "cylinder_handle", cfg, provenance={"score": round(float(d.score), 3)})
        except (FrameRejected, ValueError) as ex:
            out.append({"rejected": str(ex)[:120], "score": float(d.score), "box": [float(v) for v in d.box_xyxy]}); continue
        C = np.asarray(o.cov6, float)
        out.append({"xy": [float(o.position[0]), float(o.position[1])], "rim_z": float(o.position[2]), "radius": float(o.dims_m[0]),
                    "visible_h": float(o.dims_m[1]), "score": float(d.score), "sigma_xy_m": float(math.sqrt(max(C[0, 0], C[1, 1]))),
                    "n_points": int(o.n_points), "residual_m": float(o.residual_m), "box": [float(v) for v in d.box_xyxy],
                    "quality": list(o.quality), "sensor": frame.sensor_id})
    return sorted([c for c in out if "xy" in c], key=lambda c: -c["score"]) + [c for c in out if "xy" not in c]


COSMOS_URL = os.environ.get("CROSSBOT_COSMOS_URL", "http://127.0.0.1:8001")
COSMOS_MODEL = os.environ.get("CROSSBOT_COSMOS_MODEL", "cosmos-reason2-8b")
VLLM_ENV = Path.home() / ".config/crossbot/vllm.env"


def _cosmos_key() -> str:
    for line in (VLLM_ENV.read_text().splitlines() if VLLM_ENV.exists() else []):
        k, _, v = line.partition("=")
        if "KEY" in k.upper() and v.strip():
            return v.strip().strip('"')
    return os.environ.get("VLLM_API_KEY", "")


def cosmos_point(rgb: np.ndarray, query: str, timeout_s: float = 60.0):
    """Ask Cosmos-Reason2 (the shared vLLM server) to point at the object `query` describes in one image. Returns
    ((x_px, y_px) or None, raw answer text). The model answers point_2d in 0-1000 normalised image coordinates (checked on
    848x480 frames: y up to 650), converted here to pixels. None = no parsable point (unreachable, refused, no object)."""
    from crossbot.perception import grounding_2b
    if grounding_2b.enabled():                    # run flag: object grounding through the 2B RoboPoint LoRA (still one vote next to SAM 3)
        return grounding_2b.point(rgb, query)
    import base64, io, json, re, urllib.request
    from PIL import Image
    h, w = rgb.shape[:2]; buf = io.BytesIO(); Image.fromarray(np.asarray(rgb, np.uint8)).save(buf, "PNG")
    q = query + ' Answer only JSON: {"point_2d": [x, y], "label": "..."}. If it is not visible answer {"point_2d": null}.'
    body = {"model": COSMOS_MODEL, "temperature": 0, "max_tokens": 1500, "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()}},
        {"type": "text", "text": q}]}]}
    req = urllib.request.Request(COSMOS_URL + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Authorization": "Bearer " + _cosmos_key(), "Content-Type": "application/json"})
    try:
        m = json.load(urllib.request.urlopen(req, timeout=timeout_s))["choices"][0]["message"]
    except Exception as ex:                       # server down: caller falls back to SAM 3 alone and records it
        return None, "error: " + str(ex)[:120]
    txt = " ".join(str(m.get(k) or "") for k in ("content", "reasoning_content", "reasoning"))
    hit = re.findall(r'"point_2d"\s*:\s*\[\s*([0-9.]+)\s*,\s*([0-9.]+)\s*\]', txt)
    if not hit:
        return None, txt[-200:]
    nx, ny = (float(v) for v in hit[-1])
    return (nx / 1000.0 * w, ny / 1000.0 * h), txt[-200:]
