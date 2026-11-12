"""Cross-Bot perception: open-vocabulary segmentation (official Meta SAM 3) -> per-video tracks -> registered metric
depth -> map-frame object observations with uncertainty -> explicit cross-view/time/robot association -> portable
memory-ingest records. See docs/PERCEPTION.md.

The geometric core (types, geometry, sync, visibility, association, memory_contract, adapters) is numpy-only and runs in
.venv_crossbot. SAM 3 inference (segmenter_sam3) needs the isolated env ~/Dhruv/envs/sam3 (tools/perception/setup_sam3_env.sh).
"""
from .types import (CameraIntrinsics, DepthModel, RGBDFrame, Detection2D, ObjectObservation, OBSERVATION_SCHEMA,
                    FrameRejected)
from .geometry import measure_object, backproject, transform_points, is_rigid
from .association import ObjectAssociator, AssociationConfig
from .pipeline import PerceptionPipeline, PipelineConfig

__all__ = ["CameraIntrinsics", "DepthModel", "RGBDFrame", "Detection2D", "ObjectObservation", "OBSERVATION_SCHEMA",
           "FrameRejected", "measure_object", "backproject", "transform_points", "is_rigid", "ObjectAssociator",
           "AssociationConfig", "PerceptionPipeline", "PipelineConfig"]
