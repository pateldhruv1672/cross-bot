"""OFFLINE replay of the G1 team layer against the REAL G1 cafe controller + DirBridge (skill layer 005d362), no Isaac.

The controller, its admission (ego_motion), observation (top_camera), coverage (top_perception) and the DirBridge file protocol
are the skill layer's code, imported unchanged. Only the BODY is stubbed here (labelled; never robot evidence):
  * pose: a kinematic integrator of the controller's own drive(vx, vy, wz) commands (no physics, no GR00T);
  * frames (5 Hz), one of:
      fixture  full-sphere FIXTURE lidar (not the MID-360) in an empty 8 m room, no depth returns, no people, no tables
               (the skill layer's accepted-case fixture, re-created here; its driver was not committed);
      tc_r1    the REAL Isaac capture ~/Dhruv/sim-eval/g1_topcap/tc_r1/bench_0 (table_b south stance, unloaded, stock sensors
               + added top camera): top RGB, top depth, MID-360 points with their exact poses, re-stamped as new frames so
               freshness passes; the robot does not move (every step there is refused); arm encoders were not stored in the
               capture, so the self mask uses arms at 0 rad (the bench pose of that capture);
  * perception: fixture -> ok with no people and no tables; tc_r1 -> the producer's PerceptionWorker on the shared SAM 3
    service (127.0.0.1:18741) on each re-stamped frame (real masks on the real image), or 'unavailable' with the reason.
"""
from __future__ import annotations
import os
import json, math, threading, time
from pathlib import Path

import numpy as np

TC_R1 = Path.home() / "Dhruv/sim-eval/g1_topcap/tc_r1"


def _rz(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


class StubBody:
    pose_source = "HARNESS kinematic integrator of the controller's drive commands (stub, not odometry)"
    pose_fallback = None
    top_cam_on = True

    def __init__(self, frames: str, pose=(0.0, 0.0, 0.0), sigma_xy=0.05, sigma_yaw=1.0, use_sam3=True):
        from crossbot.robots.g1.model import default_model
        from crossbot.robots.g1 import top_camera as TC
        self.TC, self.model, self.kind = TC, default_model(), frames
        self.x, self.y, self.yaw = float(pose[0]), float(pose[1]), math.radians(float(pose[2]))
        self.zb, self.sig = 0.79, {"xy_m": sigma_xy, "yaw_deg": sigma_yaw}
        self.cmd = (0.0, 0.0, 0.0); self.drives = []; self.n = 0; self.next_t = 0.0; self._top = None; self._ring = []
        self.ring_keep = 20                       # as cafe_body (_top_ring[-20:]); the E1 emulation raises it (labelled)
        self.perc, self.fixture_perc = None, {}
        # LABELLED harness fixture: people result of the fixture frames: ok (none seen) | unavailable | none (no result, pending)
        self.fixture_people = os.environ.get("CROSSBOT_HARNESS_FIXTURE_PEOPLE", "ok")
        # LABELLED harness fixture (v10Review): fixture frames go through the producer's REAL PerceptionWorker with a FAKE segmenter
        # that returns one 'person' mask over a depth patch drawn into the fixture depth: sparse (two depth clusters of 45 points
        # each, below PERSON_MIN_POINTS) | nodepth (mask over pixels without valid depth) | arm (mask over the robot's own hand,
        # depth from its encoder-FK segment). Not a measurement.
        self.fixture_seg = os.environ.get("CROSSBOT_HARNESS_FIXTURE_SEG") or None
        self._seg_patch = None
        if frames == "fixture" and self.fixture_seg:
            from crossbot.robots.g1.top_perception import PerceptionWorker
            body = self
            class _FakeSeg:
                name = "harness fake segmenter (labelled fixture)"
                def segment(self_, rgb, concepts):
                    class D: pass
                    # LABELLED harness settings: CROSSBOT_HARNESS_SEG_DELAY_S replays SAM 3 latency (v13_r1: perceived frames already
                    # > 0.5 s old when published); fixture mode 'empty' returns no detection (people ok, none seen)
                    _dl = float(os.environ.get("CROSSBOT_HARNESS_SEG_DELAY_S") or 0.0)
                    if _dl > 0:
                        time.sleep(_dl)
                    if body.fixture_seg == "empty":
                        return []
                    d = D(); p = body._seg_patch or {}
                    d.mask = p.get("mask", np.zeros((480, 640), bool)); d.score = 0.9; d.label = "person"
                    vv, uu = np.nonzero(d.mask)
                    d.box_xyxy = [float(uu.min()), float(vv.min()), float(uu.max()), float(vv.max())] if len(uu) else [0.0, 0.0, 0.0, 0.0]
                    return [d]
            self.perc = PerceptionWorker(lambda: _FakeSeg())
        if frames == "tc_r1":
            self._load_tc_r1()
            if use_sam3:
                from crossbot.robots.g1.top_perception import PerceptionWorker
                from crossbot.perception.sam3_client import Sam3Client
                try:
                    sem = json.loads((Path(__file__).resolve().parents[4] / "envs/coffee_lab/maps/coffee_lab_semantic.json").read_text())
                    hint = {t_["id"]: t_["centre"][:2] for t_ in sem.get("delivery_tables", [])}
                except Exception:
                    hint = None
                self.perc = PerceptionWorker(lambda: Sam3Client(port=18741, timeout_s=8.0, connect_timeout_s=5.0, host="127.0.0.1"), map_tables=hint)

    # ---------------- G1Body protocol ----------------
    def setup(self, stage, world, lab_frame): pass
    def cameras(self): return []
    def stop(self): self.cmd = (0.0, 0.0, 0.0)
    def fallen(self): return False
    def hand_contacts_N(self): return {"left": 0.0, "right": 0.0}
    def pose_lab(self): return [round(self.x, 4), round(self.y, 4), self.zb, round(math.degrees(self.yaw), 3)]
    def pose_sigma(self): return dict(self.sig)

    def drive(self, vx, vy, wz, posture):
        self.cmd = (float(vx), float(vy), float(wz))
        if abs(vx) + abs(vy) + abs(wz) > 1e-9:
            self.drives.append({"t": time.time(), "vx": vx, "vy": vy, "wz": wz, "posture": posture})

    def top_view_frame(self, frame_id=None):
        if frame_id is None:
            return self._top
        return next((f for f in reversed(self._ring) if f["frame_id"] == frame_id), None)

    def top_perception(self, frame_id):
        if self.kind == "fixture" and self.perc is None:
            return self.fixture_perc.get(frame_id, {"status": "pending", "why": "fixture frame not perceived"})
        if self.perc is None:
            return {"status": "unavailable", "why": "harness: SAM 3 not used"}
        return self.perc.result(frame_id)

    def top_perception_completed(self):
        if self.kind == "fixture" and self.perc is None:
            return list(self.fixture_perc)
        return [] if self.perc is None else self.perc.completed()

    # ---------------- harness side ----------------
    def step(self, t, dt):
        vx, vy, wz = self.cmd
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        self.x += (vx * c - vy * s) * dt; self.y += (vx * s + vy * c) * dt; self.yaw += wz * dt
        if t >= self.next_t:
            # LABELLED harness setting: camera period (default 0.2 s = 5 Hz); CROSSBOT_HARNESS_FRAME_PERIOD_S=1.0 replays the ~1 frame
            # per wall second measured at RTF 0.18 in v13_r1 (coordinator v13r2Hold release gate)
            self.next_t = t + float(os.environ.get("CROSSBOT_HARNESS_FRAME_PERIOD_S") or 0.2); self.n += 1
            fr = self._fixture_frame(t) if self.kind == "fixture" else self._tc_frame(t)
            self._top = fr; self._ring = (self._ring + [fr])[-self.ring_keep:]
            if self.kind == "fixture" and self.perc is not None:
                self.perc.submit(fr)
            elif self.kind == "fixture":
                if self.fixture_people == "none":
                    pass                                       # no perception result at all (people stay pending)
                else:
                    ppl = self._fixture_people(fr)
                    self.fixture_perc[fr["frame_id"]] = {"status": "ok", "frame_id": fr["frame_id"], "segmenter": "fixture (no detector)", "latency_s": 0.0,
                                                         "capture_t_wall": ppl.get("capture_t_wall", fr.get("t_wall")),
                                                         "people": ppl, "tables": {"status": "ok", "items": []}}
                for k in list(self.fixture_perc)[:-self.ring_keep]:
                    self.fixture_perc.pop(k, None)
            elif self.perc is not None:
                self.perc.submit(fr)

    def _fixture_people(self, fr):
        """LABELLED harness fixture people (not a measurement). Modes: ok (none seen) | unavailable | person (one person 2.0 m at
        +60 deg on every frame) | new (that person appears from frame 9 on) | closer (2.0 m until frame 8, 1.5 m from frame 9) |
        stale (people capture time 4 s before the frame)."""
        m = self.fixture_people
        idx = int(str(fr.get("frame_id", "top_0")).split("_")[-1] or 0)
        person = lambda r: {"k": 0, "cluster": 0, "bearing_deg": 60.0, "range_m": r, "nearest_point_m": round(r - 0.15, 3), "std_m": 0.05,
                            "score": 0.9, "fixture": True}
        base = {"status": "ok", "fixture": "harness people fixture (labelled, not a measurement)", "capture_t_wall": fr.get("t_wall")}
        if m == "unavailable":
            return {"status": "unavailable", "items": [], "why": "fixture: segmenter unavailable (labelled)"}
        if m == "person":
            return {**base, "items": [person(2.0)]}
        if m == "new":
            return {**base, "items": [person(2.0)] if idx >= 9 else []}
        if m == "closer":
            return {**base, "items": [person(2.0 if idx < 9 else 1.5)]}
        if m == "stale":
            return {**base, "items": [], "capture_t_wall": float(fr.get("t_wall") or 0.0) - 4.0}
        return {**base, "items": []}

    def _pose_est(self, t):
        return {"x": round(self.x, 4), "y": round(self.y, 4), "yaw_deg": round(math.degrees(self.yaw), 3), "sigma_xy_m": self.sig["xy_m"],
                "sigma_yaw_deg": self.sig["yaw_deg"], "t_sim": round(t, 4), "source": "HARNESS stub pose (integrated drive commands)"}

    def _segs(self, T_bp):
        from crossbot.robots.g1.ego_motion import self_segments
        return self_segments(self.model, {}, T_bp, self.zb)

    def _fixture_frame(self, t):
        TC = self.TC
        from crossbot.robots.g1.top_perception import LIDAR_BIN_DEG
        az = np.radians(np.arange(-180.0, 180.0, LIDAR_BIN_DEG[0]) + LIDAR_BIN_DEG[0] / 2)       # one return per coverage bin
        el = np.radians(np.arange(-90.0, 90.0, LIDAR_BIN_DEG[1]) + LIDAR_BIN_DEG[1] / 2)
        A, E = np.meshgrid(az, el); A, E = A.ravel(), E.ravel(); n = len(A)
        d_b = np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], 1)               # base-frame directions
        o_b = np.array([0.05, 0.0, 0.45])                                                             # lidar origin, base (pelvis-relative z)
        R = _rz(self.yaw); d_w = d_b @ R.T; o_w = np.array([self.x, self.y, self.zb]) + R @ o_b
        tt = np.full(n, np.inf)
        for ax, lo, hi in ((0, -4.0, 4.0), (1, -4.0, 4.0), (2, 0.0, 3.0)):
            with np.errstate(divide="ignore", invalid="ignore"):
                for plane in (lo, hi):
                    tp = (plane - o_w[ax]) / d_w[:, ax]
                    tt = np.where((tp > 1e-6) & (tp < tt), tp, tt)
        P_w = o_w + d_w * tt[:, None]
        P_b = (P_w - np.array([self.x, self.y, self.zb])) @ R      # world -> base (rotation inverse), z relative to the pelvis
        T_bl = np.eye(4); T_bl[:3, 3] = o_b
        T_bc = self.model.transform("pelvis", TC.TOP_CAM["parent_link"], {}) @ TC.T_parent_optical()
        fid = f"top_{self.n:06d}"
        return {"frame_id": fid, "rgb_frame_id": fid, "t_sim": round(t, 4), "t_wall": time.time(),
                "rgb": np.full((480, 640, 3), 128, np.uint8), "depth": np.zeros((480, 640), np.float32), "K": TC.intrinsics(),
                "T_base_cam": T_bc, "base_height_m": self.zb,
                "lidar": {"frame_id": f"fixture@{t:.3f}", "t_sim": round(t, 4), "xyz_base": P_b, "T_base_lidar": T_bl,
                          "fov_el_deg": (-90.0, 90.0)},                                  # FULL-SPHERE fixture, not the MID-360
                "self_segments_base": self._segs(np.eye(4)), "pose_est": self._pose_est(t)} if not self.fixture_seg else \
            self._with_seg_patch({"frame_id": fid, "rgb_frame_id": fid, "t_sim": round(t, 4), "t_wall": time.time(),
                "rgb": np.full((480, 640, 3), 128, np.uint8), "depth": np.zeros((480, 640), np.float32), "K": TC.intrinsics(),
                "T_base_cam": T_bc, "base_height_m": self.zb,
                "lidar": {"frame_id": f"fixture@{t:.3f}", "t_sim": round(t, 4), "xyz_base": P_b, "T_base_lidar": T_bl, "fov_el_deg": (-90.0, 90.0)},
                "self_segments_base": self._segs(np.eye(4)), "pose_est": self._pose_est(t)})

    def _with_seg_patch(self, fr):
        """Draw the labelled fixture person patch into the frame's depth (computed once: camera-relative, robot-pose independent)."""
        K, T, zb = np.asarray(fr["K"], float), np.asarray(fr["T_base_cam"], float), float(fr["base_height_m"])
        if self._seg_patch is None:
            H, W = fr["depth"].shape
            def z_at(v, u, d):                                     # floor-up base z of pixel (u, v) at camera depth d
                pc = np.array([(u + 0.5 - K[0, 2]) / K[0, 0] * d, (v + 0.5 - K[1, 2]) / K[1, 1] * d, d])
                return float((T[:3, :3] @ pc + T[:3, 3])[2] + zb)
            mask = np.zeros((H, W), bool); dep = np.zeros((H, W), np.float32); info = {"mode": self.fixture_seg}
            u0 = W // 2 - 5
            if self.fixture_seg == "sparse":
                v0 = min(range(0, H - 9, 3), key=lambda v: abs(z_at(v + 4, u0, 2.5) - 1.0) + abs(z_at(v + 4, u0 + 7, 3.2) - 1.0))
                mask[v0:v0 + 9, u0:u0 + 10] = True
                dep[v0:v0 + 9, u0:u0 + 5] = 2.5; dep[v0:v0 + 9, u0 + 5:u0 + 10] = 3.2
                info.update(v0=v0, u0=u0, px=int(mask.sum()), cluster_px=[45, 45], depths=[2.5, 3.2], z=[round(z_at(v0 + 4, u0, 2.5), 2), round(z_at(v0 + 4, u0 + 7, 3.2), 2)])
            elif self.fixture_seg == "nodepth":
                v0 = H // 2 - 15
                mask[v0:v0 + 30, W // 2 - 15:W // 2 + 15] = True             # depth stays 0 there: no valid depth under the mask
                info.update(v0=v0, px=int(mask.sum()), depth="0 (invalid)")
            elif self.fixture_seg == "arm":
                Ti = np.linalg.inv(T); best = None
                for sg in fr.get("self_segments_base") or []:
                    p0, p1 = np.asarray(sg[0], float), np.asarray(sg[1], float)
                    for a in np.linspace(0, 1, 21):
                        p = p0 + a * (p1 - p0); q = p.copy(); q[2] -= zb
                        pc = Ti[:3, :3] @ q + Ti[:3, 3]
                        if pc[2] <= 0.25:
                            continue
                        u, v = K[0, 0] * pc[0] / pc[2] + K[0, 2], K[1, 1] * pc[1] / pc[2] + K[1, 2]
                        if 6 <= u < W - 6 and 6 <= v < H - 6 and (best is None or pc[2] < best[2]):
                            best = (int(u), int(v), float(pc[2]))
                if best:
                    u, v, d = best
                    mask[v - 5:v + 5, u - 5:u + 5] = True; dep[v - 5:v + 5, u - 5:u + 5] = d
                    info.update(u=u, v=v, depth=round(d, 3), px=int(mask.sum()))
                else:
                    info.update(error="no own-body segment point projects into the top camera image")
            self._seg_patch = {"mask": mask, "depth": dep, "info": info}
            print("[harness] fixture person patch", json.dumps(info), flush=True)
        p = self._seg_patch
        fr["depth"] = np.where(p["mask"] & (p["depth"] > 0), p["depth"], fr["depth"]).astype(np.float32)
        return fr

    def _load_tc_r1(self):
        from PIL import Image
        z = np.load(TC_R1 / "bench_0.npz")
        Tp = z["T_world_pelvis"]; yaw = math.atan2(Tp[1, 0], Tp[0, 0])
        self.x, self.y, self.yaw, self.zb = float(Tp[0, 3]), float(Tp[1, 3]), yaw, float(Tp[2, 3])
        B = np.eye(4); B[:3, :3] = _rz(yaw).T; B[:3, 3] = -_rz(yaw).T @ Tp[:3, 3]          # world -> base (origin at the pelvis)
        T_wl = z["T_world_lidar"]; P = z["lidar_xyz"].astype(float)
        P = P[np.isfinite(P).all(1) & (np.linalg.norm(P, axis=1) > 0.10)]
        P_w = (T_wl[:3, :3] @ P.T).T + T_wl[:3, 3]
        # speed (labelled): keep, per coverage bin of the lidar, only its NEAREST and FARTHEST return. Coverage (farthest per bin)
        # is unchanged; nearest-return clearance is kept per bin. 197k points per frame made the harness publish loop slower than
        # the producer's 0.5 s freshness bound (frames published stale), which is a harness artifact, not the executor's.
        from crossbot.robots.g1.top_perception import LIDAR_BIN_DEG
        o_w = T_wl[:3, 3]; V = (P_w - o_w) @ T_wl[:3, :3]; rr = np.linalg.norm(V, axis=1)
        az = np.degrees(np.arctan2(V[:, 1], V[:, 0])); el = np.degrees(np.arcsin(np.clip(V[:, 2] / np.maximum(rr, 1e-9), -1, 1)))
        key = np.floor((az + 180) / LIDAR_BIN_DEG[0]).astype(int) * 100000 + np.floor((el + 90) / LIDAR_BIN_DEG[1]).astype(int)
        order = np.lexsort((rr, key)); ks = key[order]
        first = np.r_[True, ks[1:] != ks[:-1]]; last = np.r_[ks[1:] != ks[:-1], True]
        keep = np.unique(np.r_[order[first], order[last]])
        self.tc_lidar_points = {"raw": int(len(P_w)), "kept": int(len(keep))}
        P_w = P_w[keep]
        self.tc = {"xyz_base": (B[:3, :3] @ P_w.T).T + B[:3, 3], "T_base_lidar": B @ T_wl,
                   "T_base_cam": B @ z["T_world_top_usd"] @ np.diag([1.0, -1.0, -1.0, 1.0]),
                   "depth": z["top_depth"].astype(np.float32), "K": z["top_K"],
                   "rgb": np.asarray(Image.open(TC_R1 / "bench_0_top_rgb.png").convert("RGB"), np.uint8),
                   "T_bp": np.block([[_rz(yaw).T @ Tp[:3, :3], np.zeros((3, 1))], [np.zeros((1, 3)), np.ones((1, 1))]])}

    def _tc_frame(self, t):
        fid = f"top_{self.n:06d}"; c = self.tc
        return {"frame_id": fid, "rgb_frame_id": fid, "t_sim": round(t, 4), "t_wall": time.time(), "rgb": c["rgb"], "depth": c["depth"],
                "K": c["K"], "T_base_cam": c["T_base_cam"], "base_height_m": self.zb,
                "lidar": {"frame_id": f"tc_r1_mid360@{t:.3f}", "t_sim": round(t, 4), "xyz_base": c["xyz_base"], "T_base_lidar": c["T_base_lidar"]},
                "self_segments_base": self._segs(c["T_bp"]), "pose_est": self._pose_est(t),
                "source_note": "REAL Isaac capture tc_r1/bench_0, re-stamped (static robot)"}


class RealExec(threading.Thread):
    """The skill layer's G1CafeController + DirBridge on a stub body, stepped at 50 Hz wall time in this process."""

    def __init__(self, run_dir: Path, frames: str, pose=(0.0, 0.0, 0.0), use_sam3=True, host: str = "bridge"):
        super().__init__(daemon=True)
        import yaml
        from crossbot.robots.g1.cafe_controller import G1CafeController, DirBridge
        layout = yaml.safe_load((Path(__file__).resolve().parents[4] / "envs/coffee_lab/layout.yaml").read_text())
        self.body = StubBody(frames, pose, use_sam3=use_sam3)
        self.ctl = G1CafeController(self.body, layout)
        self.run_dir = Path(run_dir); self.run_dir.mkdir(parents=True, exist_ok=True)
        self.body.step(0.0, 0.0)
        self.host, self.bridge, self.core = host, None, None
        if host == "hostcore":
            # the REAL cafe host core (cafe_host_core.HostCore): one G1 slot built through a factory binding; the slot dir is
            # <run_dir.parent>/<run_dir.name> = run_dir, so the team's file protocol and the published top view land where they do
            # under cafe_host. Top-view publication then comes only from the controller's host_tick hook (no DirBridge).
            import sys as _sys, types as _types
            from crossbot.agents.team.core.cafe_host_core import HostCore
            mod = _types.ModuleType("crossbot_harness_hostbind"); mod.make = lambda host_ctx, _c=self.ctl, **kw: _c
            _sys.modules["crossbot_harness_hostbind"] = mod
            self.core = HostCore(self.run_dir.parent, [{"robot": "g1", "executor": self.run_dir.name, "factory": "crossbot_harness_hostbind:make",
                                                        "kwargs": {}}], required=("g1",))
            self.core.build(None)
            self.core.slots[0].write_ready(0.0)
        else:
            self.bridge = DirBridge(str(self.run_dir), self.ctl)
        self.stop_ev, self.t, self.errors = threading.Event(), 0.0, []
        self.ready_on_frame, self._last_pub = False, None     # LABELLED emulation of contractChanges E4b (not the skill layer's code)

    def run(self):
        dt = 0.02
        while not self.stop_ev.is_set():
            t0 = time.time()
            try:
                self.body.step(self.t, dt)
                if self.core is not None:
                    self.core.tick(self.t, dt)
                else:
                    self.bridge.tick(self.t, dt)
                pass
            except Exception as ex:      # noqa: BLE001
                self.errors.append(f"{type(ex).__name__}: {str(ex)[:300]}")
            self.t += dt
            time.sleep(max(0.0, dt - (time.time() - t0)))

    def results(self):
        out = []
        for p in sorted((self.run_dir / "res").glob("*.json")):
            try:
                out.append(json.loads(p.read_text()))
            except Exception:
                pass
        return out


def send(run_dir: Path, seq: str, skill: str, params: dict, wait_s: float = 60.0) -> dict:
    """Write one command in the file protocol and wait for its result."""
    run_dir = Path(run_dir)
    tmp = run_dir / "cmd" / (seq + ".tmp"); tmp.write_text(json.dumps({"seq": seq, "robot": "g1", "skill": skill, "params": params}))
    tmp.replace(run_dir / "cmd" / (seq + ".json"))
    t_end = time.time() + wait_s
    while time.time() < t_end:
        p = run_dir / "res" / (seq + ".json")
        if p.exists():
            try:
                return json.loads(p.read_text())
            except Exception:
                pass
        time.sleep(0.05)
    return {"seq": seq, "timeout": True}


def emulate_e1(ctl):
    """LABELLED emulation of contractChanges E1 (NOT the skill layer's code): coverage_req answered for any frame the executor
    still holds, freshness judged at capture time and the age reported; admission unchanged."""
    from crossbot.robots.g1.top_camera import build_observation
    from crossbot.robots.g1.top_perception import evaluate_step
    from crossbot.robots.g1 import carry_clearance as CC

    def cov_held(step, frame_id=None, now_wall=None, _c=ctl):
        fr = _c.body.top_view_frame(frame_id)
        if fr is None:
            return {"step": step, "status": "unknown", "why": f"frame {frame_id} not held", "emulated": "E1"}
        obs = build_observation(fr, fr["t_wall"], perception=None)
        r = evaluate_step(step, obs, fr, CC.footprint(tray_x=0.0, tray_depth=0.0, tray_len=0.0, hand_out=0.0))
        r.update({"frame_age_s": round(time.time() - fr["t_wall"], 2), "emulated": "E1 coverage on a held frame"})
        return r
    ctl.coverage = cov_held


def emulate_e3(ctl, run_dir):
    """LABELLED emulation of contractChanges E3 (NOT the skill layer's code): admission accepts a cited frame that is still held
    and published (its RGB file exists), not only the latest one; every other gate (age <= 0.5 s, pose skew, sigma, coverage,
    clearance) is the executor's own and unchanged."""
    orig = ctl._cited_observation

    def cited(frame_id, now_wall, _o=orig, _d=Path(run_dir)):
        obs = _o(frame_id, now_wall)
        if obs is not None and not obs.get("rgb") and obs.get("frame_id") == frame_id and (_d / "top" / f"{frame_id}_rgb.png").exists():
            obs["rgb"] = {"path": str(_d / "top" / f"{frame_id}_rgb.png"), "frame_id": frame_id, "emulated": "E3 held published frame"}
        return obs
    ctl._cited_observation = cited


def main(argv=None):
    """Run the real controller + DirBridge on the stub body in its OWN process (no GIL sharing with the team graph) until
    <run_dir>/STOP exists; then write <run_dir>/harness_exec.json (drive commands, errors, lidar reduction)."""
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True); ap.add_argument("--frames", default="fixture", choices=["fixture", "tc_r1"])
    ap.add_argument("--no-sam3", action="store_true"); ap.add_argument("--emulate-e1", action="store_true")
    # NOTE: the shared SAM 3 server is single-client and exits on a broken pipe; harness_topcam passes --no-sam3 unless --sam3
    ap.add_argument("--emulate-e4b", action="store_true", help="LABELLED: refresh ready.json on each published frame")
    ap.add_argument("--host", default="bridge", choices=["bridge", "hostcore"],
                    help="hostcore = drive the controller through the real cafe_host_core.HostCore slot (host_tick publication), not DirBridge")
    a = ap.parse_args(argv)
    if a.host == "hostcore" and (a.emulate_e1 or a.emulate_e4b):
        ap.error("--host hostcore runs the skill layer's code only; emulations need the DirBridge path")
    rx = RealExec(Path(a.run_dir), a.frames, use_sam3=not a.no_sam3, host=a.host)
    if a.emulate_e1:
        rx.body.ring_keep = 1000; emulate_e1(rx.ctl); emulate_e3(rx.ctl, a.run_dir)
    if a.emulate_e4b:
        # LABELLED emulation of contractChanges E4b (NOT the skill layer's code): moving frame-id enumerations are not published
        # under ready.accepts (the bridge-side check would race the 5 Hz frames and the pins); the executor's own admission
        # still validates frame_id (held, published, <= 0.5 s) and logs cited_frame_id
        _ready = rx.ctl.ready
        def ready_e4b(_r=_ready):
            d = _r()
            for sk in ("look_around", "advance"):
                acc = (d.get("accepts") or {}).get(sk)
                if isinstance(acc, dict):
                    d["accepts"][sk] = {k: v for k, v in acc.items() if k not in ("frame_id", "cited_frame_id")}
            d["emulated"] = "E4b: frame ids not enumerated under accepts (harness)"
            return d
        rx.ctl.ready = ready_e4b
        rx.bridge.ready()
    stop = Path(a.run_dir) / "STOP"
    rx.start()
    while not stop.exists():
        time.sleep(0.2)
    rx.stop_ev.set(); rx.join(5)
    if getattr(rx.body, "perc", None) is not None:
        rx.body.perc.stop(); rx.body.perc.th.join(15)      # let an in-flight SAM 3 request finish before the process exits
    (Path(a.run_dir) / "harness_exec.json").write_text(json.dumps({"frames": a.frames, "drives": len(rx.body.drives), "drive_samples": rx.body.drives[:5],
        "errors": rx.errors[:20], "emulated": (["E1 coverage on held frames", "E3 admission on a held published frame"] if a.emulate_e1 else []), "lidar": getattr(rx.body, "tc_lidar_points", None), "sim_t": round(rx.t, 2), "host": a.host,
        "host_hook_errors": (dict(rx.core.slots[0].hook_errors) if rx.core is not None else None)}, default=str))


if __name__ == "__main__":
    main()
