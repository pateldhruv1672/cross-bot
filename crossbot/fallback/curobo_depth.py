"""Depth-derived collision world for cuRobo 0.9 (runs in the cuRobo environment, ~/Dhruv/envs/curobo).

Uses cuRobo's own volumetric mapping API (curobo.perception.Mapper: block-sparse TSDF from depth images, ESDF via
compute_esdf() returned as a curobo VoxelGrid) and its robot self-filter (curobo.perception.RobotSegmenter), then plans
with the existing datagen cuRobo MotionPlanner service (crossbot.datagen.curobo_service.PlannerService) by putting the
ESDF into the planner scene (SceneCfg(voxel=[grid])) next to the analytic obstacles. nvblox_torch is not installed on
the GB10; cuRobo 0.9's Mapper replaces the nvblox path of earlier cuRobo releases.

Nothing here reads simulator state: inputs are depth images (metres), colour intrinsics, capture-time camera poses
(T_world_optical), the measured joint state of both arms, and optional carve boxes (the measured extent of the target
object or the held object, which the fingers must be allowed to reach).

Service ops added to a PlannerService instance by install(svc) (no copy of the planner code):
    depth_update(frames, joints, carve=[], world_id=None) -> {id, source, n_frames, stamp, n_occupied, ms}
    depth_plan_pose(side, q_start, goal, other_q=None, attach=None, max_attempts=8) -> plan + world verdict
    depth_plan_line(side, q_start, waypoints, other_q=None, attach=None, disable_contact=True) -> plan + world verdict
    depth_check(side, q, other_q=None) -> {min_distance_m, collision} for a joint trajectory (sim dry-run check)

    ~/Dhruv/envs/curobo/bin/python -m crossbot.fallback.curobo_depth --port 18740     (inside a memory cap)
"""
from __future__ import annotations
import argparse, hashlib, math, time
from typing import Any, Dict, List, Optional

import numpy as np

SOURCE = "depth_tsdf_esdf"


def _carve(depth: np.ndarray, K: np.ndarray, T_wo: np.ndarray, boxes: List[Dict[str, Any]]) -> np.ndarray:
    """Invalidate depth pixels whose back-projected point lies in any axis-aligned world box {'min','max'}."""
    if not boxes:
        return depth
    h, w = depth.shape
    v, u = np.mgrid[0:h, 0:w]
    z = depth
    x = (u - K[0, 2]) * z / K[0, 0]; y = (v - K[1, 2]) * z / K[1, 1]
    P = np.stack([x, y, z, np.ones_like(z)], -1).reshape(-1, 4) @ T_wo.T
    kill = np.zeros(h * w, bool)
    for b in boxes:
        lo, hi = np.asarray(b["min"], float), np.asarray(b["max"], float)
        kill |= np.all((P[:, :3] >= lo) & (P[:, :3] <= hi), axis=1)
    out = depth.copy().reshape(-1); out[kill] = 0.0
    return out.reshape(h, w)


class DepthWorld:
    def __init__(self, svc, extent=(2.0, 1.4, 1.2), center=(0.0, 0.1, 0.6), voxel=0.01, esdf_voxel=0.02,
                 depth_min=0.15, depth_max=2.5, self_filter_m=0.03):
        import torch
        from curobo.perception import Mapper, MapperCfg, RobotSegmenter
        self.torch, self.svc = torch, svc
        self.cfg = dict(extent=extent, center=center, voxel=voxel, esdf_voxel=esdf_voxel)
        self.MapperCfg, self.Mapper = MapperCfg, Mapper
        self.mapper_cfg = MapperCfg(extent_meters_xyz=tuple(extent), voxel_size=voxel, esdf_voxel_size=esdf_voxel,
                                    extent_esdf_meters_xyz=tuple(extent), grid_center=torch.tensor(center, dtype=torch.float32),
                                    truncation_distance=voxel * 4, depth_minimum_distance=depth_min, depth_maximum_distance=depth_max,
                                    minimum_tsdf_weight=0.1, decay_factor=1.0, num_cameras=1, block_size=2, device="cuda:0")
        self.mapper = None
        from crossbot.datagen import curobo_service as cs
        self.segmenter = RobotSegmenter.from_robot_file(robot_file=str(cs.CFG), distance_threshold=self_filter_m)
        self.grid = None; self.world = {"id": None, "source": SOURCE, "n_frames": 0}

    def _obs(self, depth, K, T, name):
        from curobo.types import CameraObservation, Pose
        torch = self.torch
        d = torch.tensor(depth, dtype=torch.float32, device="cuda")
        Kt = torch.tensor(K, dtype=torch.float32, device="cuda")
        pose = Pose.from_matrix(torch.tensor(T, dtype=torch.float32, device="cuda").unsqueeze(0))
        return CameraObservation(name=name, depth_image=d, pose=pose, intrinsics=Kt)

    def _self_filter(self, depth, K, T_wo, joints: Dict[str, List[float]]):
        """Remove both arms (fitted spheres at the measured joints) from the depth image, arm by arm in its base frame."""
        out = depth
        for side, q in joints.items():
            Tb = self.svc.base_inv[side] @ T_wo
            obs = self._obs(out, K, Tb, f"self_{side}")
            mask, filtered = self.segmenter.get_robot_mask(obs, self.svc._js(q))
            out = filtered.reshape(out.shape).detach().cpu().numpy() if hasattr(filtered, "detach") else np.asarray(filtered)
        return out

    def update(self, frames: List[Dict[str, Any]], joints: Dict[str, List[float]], carve: Optional[List[Dict]] = None,
               world_id: Optional[str] = None) -> Dict[str, Any]:
        t0 = time.time()
        self.mapper = self.Mapper(self.mapper_cfg)             # fresh world from the latest frames only (no stale obstacles)
        n = 0; h = hashlib.sha1()
        for f in frames:
            depth = np.asarray(f["depth_m"], np.float32)
            if f.get("scale"):
                depth = depth * float(f["scale"])
            depth = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
            K = np.asarray(f["K"], float); T = np.asarray(f["T_world_optical"], float)
            depth = _carve(depth, K, T, carve or [])
            depth = self._self_filter(depth, K, T, joints)
            obs = self._obs(depth, K, T, f.get("sensor", "cam"))
            from curobo.types import CameraObservation
            batched = CameraObservation(name=obs.name, depth_image=obs.depth_image.unsqueeze(0), pose=obs.pose,
                                        intrinsics=obs.intrinsics.unsqueeze(0))
            self.mapper.integrate(batched)
            h.update(f"{f.get('sensor')}{f.get('stamp')}".encode()); n += 1
        self.grid = self.mapper.compute_esdf()
        occ = self.mapper.extract_occupied_voxels(surface_only=True)
        n_occ = int(getattr(occ, "num_voxels", 0) or (len(occ.positions) if hasattr(occ, "positions") else 0))
        self.world = {"id": world_id or "dw_" + h.hexdigest()[:12], "source": SOURCE, "n_frames": n,
                      "stamp": max([float(f.get("stamp", 0)) for f in frames] or [0]), "n_occupied": n_occ,
                      "voxel_m": self.cfg["voxel"], "esdf_voxel_m": self.cfg["esdf_voxel"], "ms": round((time.time() - t0) * 1000)}
        return dict(self.world)

    def scene_grid(self, side):
        """ESDF VoxelGrid expressed in `side`'s base frame (planner frame)."""
        from curobo._src.geom.types import VoxelGrid
        from crossbot.datagen.curobo_service import T_from, R_to_quat
        g = self.grid
        p = list(g.pose) if g.pose is not None else [0, 0, 0, 1, 0, 0, 0]
        T = self.svc.base_inv[side] @ T_from(p[:3], p[3:7])
        return VoxelGrid(name="depth_esdf", dims=list(g.dims), voxel_size=g.voxel_size, feature_tensor=g.feature_tensor,
                         xyzr_tensor=g.xyzr_tensor, feature_dtype=g.feature_dtype,
                         pose=T[:3, 3].tolist() + R_to_quat(T[:3, :3]).tolist())


def install(svc, **world_kw):
    """Add depth ops to a running crossbot.datagen.curobo_service.PlannerService (method injection, no copy)."""
    from curobo._src.geom.types import SceneCfg
    dw = DepthWorld(svc, **world_kw)
    svc.depth = dw
    base_scene = svc._scene

    def scene_with_depth(side, obstacles, other_spheres=None):
        sc = base_scene(side, obstacles, other_spheres)
        if dw.grid is None:
            raise RuntimeError("no depth world: call depth_update first")
        return SceneCfg(cuboid=sc.cuboid, mesh=sc.mesh, voxel=[dw.scene_grid(side)])

    def verdict(out):
        out["world"] = dict(dw.world); out["collision_free"] = bool(out.get("success"))
        return out

    def with_depth(fn):
        def call(side, q_start, other_q=None, attach=None, **kw):
            other = svc.spheres("right" if side == "left" else "left", other_q) if other_q is not None else None
            svc._scene = scene_with_depth
            try:
                return verdict(fn(side=side, q_start=q_start, obstacles=[], other_spheres=other, attach=attach, **kw))
            finally:
                svc._scene = base_scene
        return call

    svc.depth_update = lambda frames, joints, carve=None, world_id=None: dw.update(frames, joints, carve, world_id)
    svc.depth_plan_pose = with_depth(lambda **kw: svc.plan_pose(**kw))
    svc.depth_plan_line = with_depth(lambda **kw: svc.plan_waypoints(**kw))

    def depth_check(side, q, other_q=None):
        """Dry-run check of an arbitrary joint trajectory: minimum signed distance of the arm spheres to the depth ESDF."""
        torch = dw.torch
        g = dw.grid
        feat = g.feature_tensor.reshape(-1)
        dims = [round(d / g.voxel_size) for d in g.dims]
        p = list(g.pose) if g.pose is not None else [0, 0, 0, 1, 0, 0, 0]
        from crossbot.datagen.curobo_service import T_from
        Tinv = np.linalg.inv(T_from(p[:3], p[3:7]))
        worst = math.inf
        for qi in q:
            for x, y, z, r in svc.spheres(side, qi):
                l = (Tinv @ np.array([x, y, z, 1.0]))[:3]
                idx = np.floor((l + np.array(g.dims) / 2) / g.voxel_size).astype(int)
                if np.any(idx < 0) or np.any(idx >= np.array(dims)):
                    continue
                k = (idx[2] * dims[1] + idx[1]) * dims[0] + idx[0]
                worst = min(worst, float(feat[k].item()) - r) if k < feat.numel() else worst
        return {"min_distance_m": None if worst == math.inf else round(worst, 4), "collision": worst < 0, "world": dict(dw.world)}

    svc.depth_check = depth_check
    return dw


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=18740); ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()
    from multiprocessing.connection import Listener
    from crossbot.datagen import curobo_service as cs
    svc = cs.PlannerService(); install(svc)
    print(f"DEPTH_PLANNER_READY port={a.port} warmup={svc.warmup_s:.1f}s", flush=True)
    with Listener((a.host, a.port), authkey=cs.AUTH) as lis:
        while True:
            conn = lis.accept()
            try:
                while True:
                    try:
                        m = conn.recv()
                    except (EOFError, OSError):
                        break
                    t = time.time()
                    try:
                        out = svc.handle(m)
                    except Exception as e:
                        import traceback
                        out = {"success": False, "error": repr(e), "trace": traceback.format_exc()[-2000:]}
                    if not isinstance(out, dict):
                        out = {"result": out}
                    out["_s"] = round(time.time() - t, 3)
                    conn.send(out)
            finally:
                conn.close()


if __name__ == "__main__":
    main()
