"""Frame -> detections (SAM 3 or provided per-video tracks) -> metric geometry -> immutable observations ->
association -> missing-object checks -> artifacts + memory-ingest records."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from . import artifacts
from .association import ObjectAssociator, color_hist
from .geometry import measure_object
from .memory_contract import entity_record, event_record, observation_record, write_jsonl
from .sync import check_frame
from .types import Detection2D, FrameRejected, ObjectObservation, RGBDFrame, freeze_cov


@dataclass
class PipelineConfig:
    erode_px: int = 2
    min_points: int = 30
    min_score: float = 0.4
    max_pose_dt_s: float = 1e-3
    save_artifacts: bool = True
    out_dir: Optional[str] = None
    cloud_stride: int = 2
    provenance: Dict[str, Any] = field(default_factory=dict)   # segmenter model/revision, code commit, ...
    merge_duplicates: bool = True
    self_body_concepts: Sequence[str] = ()      # e.g. ("robot hand", "robot arm") for a robot that sees its own body
    self_overlap: float = 0.6                   # fraction of a detection's mask inside self-body masks -> rejected


class PerceptionPipeline:
    def __init__(self, segmenter=None, associator: Optional[ObjectAssociator] = None, cfg: Optional[PipelineConfig] = None):
        self.seg = segmenter
        self.assoc = associator or ObjectAssociator()
        self.cfg = cfg or PipelineConfig()
        self.rejected: List[dict] = []
        self._ev_written = 0
        if self.cfg.out_dir:
            os.makedirs(self.cfg.out_dir, exist_ok=True)

    def observe(self, frame: RGBDFrame, d: Detection2D, refs=()) -> (ObjectObservation, dict):
        geo = None
        if frame.depth_m is not None:
            geo = measure_object(frame.depth_m, frame.intrinsics, d.mask, frame.T_map_optical, frame.depth_model,
                                 erode_px=self.cfg.erode_px, min_points=self.cfg.min_points,
                                 pose_sigma_m=frame.pose_sigma_m, return_points=True)
        quality = tuple(geo["quality"]) if geo else ("rgb_only_no_depth",)
        measured = bool(geo and geo["measured"])
        prov = dict(self.cfg.provenance); prov.update({"segmenter": d.segmenter, "frame_source": frame.source,
                                                         "depth_model": frame.depth_model.name, "pose_sigma_m": frame.pose_sigma_m,
                                                         "centroid_kind": "visible_surface"})
        obs = ObjectObservation(
            obs_id=ObjectObservation.make_id(frame.robot_id, frame.sensor_id, frame.stamp_s, d.concept, d.track_namespace, d.local_track_id, d.box_xyxy),
            robot_id=frame.robot_id, sensor_id=frame.sensor_id, stamp_s=float(frame.stamp_s), clock=frame.clock,
            map_frame=frame.map_frame, optical_frame=frame.optical_frame, concept=d.concept, score=round(float(d.score), 4),
            box_xyxy=tuple(round(float(b), 1) for b in d.box_xyxy), track_namespace=d.track_namespace, local_track_id=d.local_track_id,
            centroid_m=tuple(float(v) for v in geo["centroid"]) if measured else None,
            covariance_m2=freeze_cov(geo["cov"]) if measured else None,
            extent_m=tuple(float(v) for v in geo["extent"]) if measured else None,
            extent_lower_bound=bool(geo["extent_lower_bound"]) if geo else True,
            n_mask_px=int(d.mask.sum()), n_depth_points=int(geo["n_points"]) if geo else 0,
            n_inliers=int(geo["n_inliers"]) if geo else 0, valid_depth_fraction=round(float(geo["valid_fraction"]), 4) if geo else 0.0,
            depth_median_m=(round(float(geo["depth_median"]), 4) if geo and geo["depth_median"] is not None else None),
            quality=quality, measured=measured, refs=tuple(refs), provenance=tuple(sorted(prov.items(), key=lambda kv: kv[0])),
            measurement_sigma_m=tuple(float(v) for v in np.sqrt(np.diag(geo["cov_measurement"]))) if measured else None)
        return obs, (geo or {})

    def process(self, frame: RGBDFrame, concepts: Sequence[str], detections: Optional[List[Detection2D]] = None,
                tag: Optional[str] = None) -> Dict[str, Any]:
        try:
            check_frame(frame, self.cfg.max_pose_dt_s, self.cfg.max_pose_dt_s)
        except FrameRejected as e:
            self.rejected.append({"frame": frame.key, "reason": str(e)})
            return {"frame": frame.key, "rejected": str(e), "observations": [], "associations": []}
        self.assoc.begin_frame(frame.stamp_s)     # stateless baseline (S6) forgets previous instants; persistent: no-op
        if detections is None:
            if self.seg is None:
                raise ValueError("no segmenter and no detections")
            detections = self.seg.segment(frame.rgb, concepts)
        detections = [d for d in detections if d.score >= self.cfg.min_score]
        self_rejects = []
        if self.cfg.self_body_concepts:
            body = [d.mask for d in detections if d.concept in self.cfg.self_body_concepts]
            if body:
                bm = np.logical_or.reduce(body)
                keep = []
                for d in detections:
                    if d.concept not in self.cfg.self_body_concepts and d.mask.sum() and (d.mask & bm).sum() / d.mask.sum() >= self.cfg.self_overlap:
                        self_rejects.append({"concept": d.concept, "score": d.score, "local_track_id": d.local_track_id,
                                             "reason": "mask lies on the robot's own body (self-body concept masks)"})
                    else:
                        keep.append(d)
                detections = keep
        stem = tag or f"{frame.robot_id}_{frame.sensor_id}_{frame.stamp_s:09.3f}"
        fdir = os.path.join(self.cfg.out_dir, stem) if (self.cfg.out_dir and self.cfg.save_artifacts) else None
        if fdir:
            os.makedirs(fdir, exist_ok=True)
        obs_list, assoc_list, geos = [], [], []
        for k, d in enumerate(detections):
            refs = []
            if fdir:
                refs = [("mask", os.path.join(fdir, f"mask_{k:02d}.png")), ("overlay", os.path.join(fdir, "overlay.png")),
                        ("image", frame.source.get("rgb_path", "")), ("depth", frame.source.get("depth_path", ""))]
            obs, geo = self.observe(frame, d, refs)
            app = color_hist(frame.rgb, d.mask)
            if d.concept in self.cfg.self_body_concepts:
                from .association import Association
                a = Association(obs.obs_id, "self_body", None, 1.0, [], "robot's own body; not a world entity")
            else:
                a = self.assoc.associate(obs, app)
            if fdir:
                artifacts.save_mask(refs[0][1], d.mask)
                if geo.get("measured"):
                    p = os.path.join(fdir, f"cloud_{k:02d}.npz")
                    artifacts.save_cloud(p, geo["points_map"][::self.cfg.cloud_stride], frame.rgb, geo["pixels"][::self.cfg.cloud_stride], frame.map_frame)
            obs_list.append(obs); assoc_list.append(a); geos.append(geo)
        matched = {a.entity_id for a in assoc_list if a.entity_id}
        self.assoc.note_frame([a.entity_id for a in assoc_list if a.decision in ("matched", "new", "moved")])
        vis = self.assoc.check_missing(frame, set(concepts), matched, obs_list) if frame.depth_m is not None else []
        if self.cfg.merge_duplicates:
            self.assoc.merge_duplicates(frame.stamp_s)
        if fdir:
            artifacts.overlay(os.path.join(fdir, "overlay.png"), frame, detections, obs_list, assoc_list)
        if self.cfg.out_dir:
            recs = [observation_record(o, a) for o, a in zip(obs_list, assoc_list)]
            write_jsonl(os.path.join(self.cfg.out_dir, "memory_ingest.jsonl"), recs)
            new_ev = self.assoc.events[self._ev_written:]; self._ev_written = len(self.assoc.events)
            write_jsonl(os.path.join(self.cfg.out_dir, "memory_ingest.jsonl"), [event_record(e) for e in new_ev])
        # self-body detections are measured for the record but never become world entities
        return {"frame": frame.key, "rejected": None, "observations": obs_list, "associations": assoc_list,
                "visibility": vis, "dir": fdir, "self_rejected": self_rejects}

    def flush_entities(self, now_s: float) -> List[dict]:
        rows = self.assoc.query(None, now_s, include_stale=True)
        if self.cfg.out_dir:
            write_jsonl(os.path.join(self.cfg.out_dir, "memory_ingest.jsonl"),
                        [entity_record(r, self.assoc.map_frame, now_s) for r in rows])
            with open(os.path.join(self.cfg.out_dir, "entities.json"), "w") as f:
                json.dump(rows, f, indent=1)
            with open(os.path.join(self.cfg.out_dir, "rejected.json"), "w") as f:
                json.dump(self.rejected, f, indent=1)
        return rows
