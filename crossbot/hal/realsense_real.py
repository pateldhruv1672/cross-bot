"""D435i cameras read directly with pyrealsense2 (not through the HTTP preview server, which only serves
colourised depth). Per frame: RGB, raw depth (mm, depth optical frame), depth aligned to colour (mm), device
timestamps. Intrinsics and the depth->colour extrinsic come from the devices themselves.

UNTESTED ON HARDWARE as of 2026-11-11. Known serials (xarm-teleop): 134322070512 ("front"), 109622070191 ("bird");
the third camera's serial and which physical camera is which still need confirming at the bench.
"""
from __future__ import annotations
import time
from typing import Dict
import numpy as np


class RealSenseRig:
    def __init__(self, serials: Dict[str, str], width: int = 848, height: int = 480, fps: int = 15, sync_master: str = ""):
        import pyrealsense2 as rs
        self.rs, self.serials = rs, serials
        found = {d.get_info(rs.camera_info.serial_number) for d in rs.context().query_devices()}
        missing = [f"{c}={s}" for c, s in serials.items() if s not in found]
        if missing:
            raise ConnectionError(f"RealSense not found: {missing}; connected: {sorted(found)}")
        self.pipes, self.align, self.intr, self.depth_scale = {}, rs.align(rs.stream.color), {}, {}
        for cam, serial in serials.items():
            cfg = rs.config(); cfg.enable_device(serial)
            cfg.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
            cfg.enable_stream(rs.stream.color, width, height, rs.format.rgb8, fps)
            pipe = rs.pipeline(); prof = pipe.start(cfg)
            dev = prof.get_device(); ds = dev.first_depth_sensor()
            if sync_master:      # hardware sync needs the sync cable; 1 = master, 2 = slave
                try:
                    ds.set_option(rs.option.inter_cam_sync_mode, 1 if cam == sync_master else 2)
                except Exception:
                    pass
            self.depth_scale[cam] = ds.get_depth_scale()
            cs = prof.get_stream(rs.stream.color).as_video_stream_profile(); dsp = prof.get_stream(rs.stream.depth).as_video_stream_profile()
            k = lambda i: {"fx": i.fx, "fy": i.fy, "cx": i.ppx, "cy": i.ppy, "width": i.width, "height": i.height, "model": str(i.model), "coeffs": list(i.coeffs)}
            ex = dsp.get_extrinsics_to(cs)
            T = np.eye(4); T[:3, :3] = np.asarray(ex.rotation).reshape(3, 3).T; T[:3, 3] = ex.translation
            self.intr[cam] = {"serial": serial, "K_color": k(cs.get_intrinsics()), "K_depth": k(dsp.get_intrinsics()), "T_color_depth": T.tolist(),
                              "firmware": dev.get_info(rs.camera_info.firmware_version)}
            self.pipes[cam] = pipe

    def read(self, timeout_ms: int = 1000):
        frames, ts = {}, {}
        for cam, pipe in self.pipes.items():
            fs = pipe.wait_for_frames(timeout_ms)
            d, c = fs.get_depth_frame(), fs.get_color_frame()
            al = self.align.process(fs).get_depth_frame()
            to_mm = self.depth_scale[cam] * 1000.0
            conv = lambda f: np.round(np.asanyarray(f.get_data()).astype(np.float32) * to_mm).clip(0, 65535).astype(np.uint16)
            frames[cam] = {"rgb": np.asanyarray(c.get_data()).copy(), "depth_mm": conv(d), "aligned_mm": conv(al)}
            ts[cam] = c.get_timestamp() / 1000.0           # device clock domain, see frame.get_frame_timestamp_domain()
        return frames, ts, time.time()

    def close(self):
        for p in self.pipes.values():
            p.stop()
