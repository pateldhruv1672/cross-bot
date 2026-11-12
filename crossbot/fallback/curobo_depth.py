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
    depth_check(side, q, other_q=None, attach=None) -> {collision, max_penetration_cost_m, scope, world}: dry-run of a
        joint trajectory against the SAME scene a plan uses (depth ESDF in `side`'s base frame + the other arm's
        spheres at other_q + the attached held box), loaded explicitly for this check

Every frame must carry a finite capture `stamp` (sensor clock); a frame without one is refused, never stamped 0.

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
                 depth_min=0.15, depth_max=2.5, self_filter_m=0.03, image_width=160, image_height=120):
        import torch
        from curobo.perception import Mapper, MapperCfg, RobotSegmenter
        self.torch, self.svc = torch, svc
        self.cfg = dict(extent=extent, center=center, voxel=voxel, esdf_voxel=esdf_voxel)
        self.MapperCfg, self.Mapper = MapperCfg, Mapper
        self.mapper_cfg = MapperCfg(extent_meters_xyz=tuple(extent), voxel_size=voxel, esdf_voxel_size=esdf_voxel,
                                    extent_esdf_meters_xyz=tuple(extent), grid_center=torch.tensor(center, dtype=torch.float32),
                                    truncation_distance=voxel * 4, depth_minimum_distance=depth_min, depth_maximum_distance=depth_max,
                                    minimum_tsdf_weight=0.1, decay_factor=1.0, num_cameras=1, block_size=2, device="cuda:0",
                                    image_height=image_height, image_width=image_width)
        self.mapper = None
        # cuRobo 0.9's factory defaults ops_dtype to bfloat16 but the sphere mask kernel accepts float16/float32.
        # Reuse the existing planner kinematics, with the documented constructor's explicit ops_dtype.
        self.segmenter = RobotSegmenter(svc.mp.kinematics, distance_threshold=self_filter_m, ops_dtype=torch.float32)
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
            obs.depth_image = obs.depth_image.unsqueeze(0)
            obs.intrinsics = obs.intrinsics.unsqueeze(0)
            mask, filtered = self.segmenter.get_robot_mask(obs, self.svc._js(q))
            out = filtered.reshape(out.shape).detach().cpu().numpy() if hasattr(filtered, "detach") else np.asarray(filtered)
        return out

    def update(self, frames: List[Dict[str, Any]], joints: Dict[str, List[float]], carve: Optional[List[Dict]] = None,
               world_id: Optional[str] = None) -> Dict[str, Any]:
        t0 = time.time()
        self.mapper = self.Mapper(self.mapper_cfg)             # fresh world from the latest frames only (no stale obstacles)
        n = 0; h = hashlib.sha1(); stamps = []
        for f in frames:                                       # no capture stamp -> no freshness -> refuse the world
            try:
                st = float(f["stamp"])
            except (KeyError, TypeError, ValueError):
                raise ValueError(f"depth frame from {f.get('sensor')!r} has no capture stamp") from None
            if not math.isfinite(st):
                raise ValueError(f"depth frame from {f.get('sensor')!r} has a non-finite capture stamp")
            stamps.append(st)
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
            rgb = np.asarray(f["rgb"], np.uint8) if f.get("rgb") is not None else np.zeros(depth.shape + (3,), np.uint8)
            rgb_t = self.torch.tensor(rgb, dtype=self.torch.uint8, device="cuda").unsqueeze(0)   # Mapper requires colour (texture only)
            batched = CameraObservation(name=obs.name, depth_image=obs.depth_image.unsqueeze(0), rgb_image=rgb_t, pose=obs.pose,
                                        intrinsics=obs.intrinsics.unsqueeze(0))
            self.mapper.integrate(batched)
            h.update(f"{f.get('sensor')}{f.get('stamp')}".encode()); n += 1
        self.grid = self.mapper.compute_esdf()
        occ = self.mapper.extract_occupied_voxels(surface_only=True)
        n_occ = len(occ)
        self.world = {"id": world_id or "dw_" + h.hexdigest()[:12], "source": SOURCE, "n_frames": n,
                      "stamp": max(stamps), "oldest_stamp": min(stamps), "clocks": sorted({str(f.get("clock")) for f in frames}),
                      "n_occupied": n_occ,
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


DEFAULT_WORLD = dict(extent=(2.0, 1.4, 1.2), center=(0.0, 0.1, 0.6), voxel=0.01, esdf_voxel=0.02)


def make_service(world_kw=None):
    """Construct the datagen PlannerService with a cuRobo voxel (ESDF) collision cache sized to the depth world.
    The datagen constructor fixes collision_cache={'cuboid', 'mesh'}; cuRobo refuses SceneCfg(voxel=...) without a
    voxel cache ('Voxel cache not initialized'). The cache is added only for this construction (restored after), so
    the datagen code is reused unchanged. Datagen owns adding this natively (agreed 2026-11-12 02:49)."""
    from curobo.motion_planner import MotionPlannerCfg
    from crossbot.datagen import curobo_service as cs
    w = dict(DEFAULT_WORLD, **(world_kw or {}))
    orig = MotionPlannerCfg.__dict__["create"]
    fn = orig.__func__ if isinstance(orig, (classmethod, staticmethod)) else orig

    def create(*a, collision_cache=None, **kw):
        cc = dict(collision_cache or {})
        cc.setdefault("voxel", {"layers": 1, "dims": list(w["extent"]), "voxel_size": w["esdf_voxel"]})
        if isinstance(orig, classmethod):
            return fn(MotionPlannerCfg, *a, collision_cache=cc, **kw)
        return fn(*a, collision_cache=cc, **kw)
    MotionPlannerCfg.create = staticmethod(create)
    try:
        svc = cs.PlannerService()
    finally:
        MotionPlannerCfg.create = orig
    install(svc, **w)
    return svc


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

    def release_attachment():
        """Detach any held-object spheres while the world that holds their obstacle is still loaded. The planner's
        _prep() loads the new world first and detaches afterwards, which raises 'Obstacle ... not found' when the
        previous call attached an object and this one does not (measured on cuRobo 0.9.0, 2026-11-12). Returns an
        error string if the attachment state cannot be cleared (callers fail closed)."""
        am = getattr(svc.mp, "attachment_manager", None)
        if am is None or not hasattr(am, "detach"):
            return None
        try:
            am.detach()
        except Exception as e:
            return f"cannot clear the previous attachment: {type(e).__name__}: {e}"
        return None

    def with_depth(fn):
        def call(side, q_start, other_q=None, attach=None, **kw):
            bad = release_attachment()
            if bad:
                return {"success": False, "error": bad, "world": dict(dw.world), "collision_free": False}
            other = svc.spheres("right" if side == "left" else "left", other_q) if other_q is not None else None
            svc._scene = scene_with_depth
            try:
                return verdict(fn(side=side, q_start=q_start, obstacles=[], other_spheres=other, attach=attach, **kw))
            finally:
                svc._scene = base_scene
        return call

    def depth_update(frames, joints, carve=None, world_id=None):
        try:
            return dw.update(frames, joints, carve, world_id)
        except ValueError as e:                               # unstamped/invalid frames: no world, explicit error
            return {"error": str(e), "id": None, "source": SOURCE}

    svc.depth_update = depth_update
    svc.depth_plan_pose = with_depth(lambda **kw: svc.plan_pose(**kw))
    svc.depth_plan_line = with_depth(lambda **kw: svc.plan_waypoints(**kw))

    def depth_check(side, q, other_q=None, attach=None):
        """Dry-run the interpolated trajectory with cuRobo's native scene collision kernel against the SAME scene a plan
        for `side` uses: the depth ESDF in `side`'s base frame, the other arm's spheres at its measured joints (other_q)
        and the held box as attached-object spheres (attach), loaded explicitly here through the planner's own _prep()
        (no reliance on whatever scene an earlier call left loaded). Native kernels own ESDF indexing/sign,
        interpolation, link collision masks and sphere radii; a positive cost at zero activation distance means
        penetration. Self-collision is not part of this check (cuRobo's planner checks it while planning).
        """
        if dw.grid is None or not q or len(q) > 10_000:
            return {"collision": True, "error": "no depth world or invalid trajectory length"}
        if side not in ("left", "right"):
            return {"collision": True, "error": f"unknown side {side!r}"}
        torch = dw.torch
        from curobo._src.geom.collision.buffer_collision import CollisionBuffer
        from curobo.types import DeviceCfg
        bad = release_attachment()
        if bad:
            return {"collision": True, "error": bad}
        other = svc.spheres("right" if side == "left" else "left", other_q) if other_q is not None else None
        svc._scene = scene_with_depth
        try:
            svc._prep(side, [], other, attach, q[0])                 # explicit scene for this side, as plan_* load it
        finally:
            svc._scene = base_scene
        spheres, mask = [], None
        for qi in q:
            st = svc.mp.compute_kinematics(svc._js(qi))
            spheres.append(st.robot_spheres.reshape(1, 1, -1, 4).to(torch.float32).clone())
            if st.robot_collision_geometry is not None:
                mask = st.robot_collision_geometry.sphere_collision_mask
        query = torch.cat(spheres, dim=1)
        dc = DeviceCfg(device=query.device, dtype=torch.float32)
        buf = CollisionBuffer.from_shape(query.shape, dc)
        cost = svc.mp.scene_collision_checker.get_sphere_distance_raw(
            query_spheres=query, collision_buffer=buf,
            weight=torch.ones(1, device=query.device, dtype=torch.float32),
            activation_distance=torch.zeros(1, device=query.device, dtype=torch.float32),
            sphere_collision_mask=mask)
        max_cost = float(cost.max().item())
        return {"max_penetration_cost_m": round(max_cost, 6), "collision": max_cost > 1e-6,
                "checker": "curobo.SceneCollision.get_sphere_distance_raw",
                "scope": {"side": side, "other_arm": other is not None, "attached": bool(attach), "self_collision": False,
                          "n_waypoints": len(q)},
                "world": dict(dw.world)}

    svc.depth_check = depth_check
    return dw


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=18740); ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()
    from multiprocessing.connection import Listener
    from crossbot.datagen import curobo_service as cs
    svc = make_service()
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
