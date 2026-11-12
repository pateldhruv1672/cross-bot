"""Derived, rebuildable artifacts: masks (PNG), per-object coloured clouds (NPZ, map frame, metres), overlays."""
from __future__ import annotations

import numpy as np

from .geometry import project

PALETTE = [(230, 101, 74), (46, 160, 140), (240, 190, 60), (90, 120, 230), (200, 80, 190), (120, 200, 80),
           (250, 140, 40), (60, 190, 230), (170, 170, 170), (220, 60, 90)]


def _cv2():
    import cv2
    return cv2


def save_mask(path, mask):
    _cv2().imwrite(path, (np.asarray(mask, bool) * 255).astype(np.uint8))


def save_cloud(path, pts_map, rgb, pixels, frame):
    u, v = pixels[:, 0], pixels[:, 1]
    np.savez_compressed(path, xyz_m=pts_map.astype(np.float32), rgb=rgb[v, u].astype(np.uint8), frame=np.array(frame))


def overlay(path, frame, dets, obs, assocs):
    cv2 = _cv2()
    img = frame.rgb[..., ::-1].astype(np.float32).copy()
    for k, d in enumerate(dets):
        col = np.array(PALETTE[k % len(PALETTE)][::-1], np.float32)
        m = np.asarray(d.mask, bool)
        img[m] = 0.55 * img[m] + 0.45 * col
    img = img.clip(0, 255).astype(np.uint8)
    for k, (d, o, a) in enumerate(zip(dets, obs, assocs)):
        col = tuple(int(c) for c in PALETTE[k % len(PALETTE)][::-1])
        x0, y0, x1, y1 = [int(round(v)) for v in d.box_xyxy]
        cv2.rectangle(img, (x0, y0), (x1, y1), col, 1, cv2.LINE_AA)
        tid = f"#{d.local_track_id}" if d.local_track_id is not None else ""
        ent = a.entity_id.split("_")[-1] if a.entity_id else a.decision
        lab = f"{d.concept}{tid} {d.score:.2f} -> {ent}"
        cv2.putText(img, lab, (x0 + 2, max(12, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(img, lab, (x0 + 2, max(12, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
        if o.centroid_m is not None:
            u, v, z = project(frame.T_map_optical, frame.intrinsics, o.centroid_m)
            if np.isfinite(u):
                cv2.drawMarker(img, (int(u), int(v)), (255, 255, 255), cv2.MARKER_CROSS, 14, 3)
                cv2.drawMarker(img, (int(u), int(v)), col, cv2.MARKER_CROSS, 14, 1)
                s = np.sqrt(np.diag(np.asarray(o.covariance_m2)))
                t = f"({o.centroid_m[0]:.3f},{o.centroid_m[1]:.3f},{o.centroid_m[2]:.3f}) +/-{1000 * s.max():.0f}mm"
                cv2.putText(img, t, (int(u) + 8, int(v) + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 3, cv2.LINE_AA)
                cv2.putText(img, t, (int(u) + 8, int(v) + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (20, 20, 20), 1, cv2.LINE_AA)
        else:
            cv2.putText(img, "no depth", (x0 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(img, f"{frame.robot_id}/{frame.sensor_id} t={frame.stamp_s:.2f}s [{frame.clock}] frame={frame.map_frame}",
                (6, frame.intrinsics.height - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(path, img)


def entity_digest(entities, min_obs: int = 5, memory_namespace: str = "") -> dict:
    """Consumer view of a run's final entities (entities.json). `reliable` = seen in at least `min_obs` measured
    observations and not provisional/missing; single-frame entities from image-edge detections are kept but flagged.
    Positions are visible-surface centroids in the map frame, not object centres or grasp/approach poses."""
    rows = []
    for e in entities:
        st = e.get("status")
        rows.append({"entity_id": e["entity_id"], "concept": e["concept"], "centroid_m": e.get("centroid_m"),
                     "sigma_m": e.get("sigma_m"), "n_obs": e.get("n_obs"), "status": st,
                     "observers": e.get("observers"), "merged_from": e.get("merged_from", []),
                     "reliable": bool(e.get("n_obs", 0) >= min_obs and st not in ("provisional", "missing"))})
    return {"schema": "crossbot-perception/entities-v1", "min_obs": min_obs, "memory_namespace": memory_namespace or None,
            "note": "visible-surface centroids (map frame); not object centres, approach or grasp poses", "entities": rows}
