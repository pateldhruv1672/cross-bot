#!/usr/bin/env python3
"""READ-ONLY bench check (no motion, ever): xArm connection, firmware, error/warn codes, joint state, TCP offset;
RealSense devices, firmware, one frame per camera with depth validity. Writes a JSON report.
    python tools/real/probe_bench.py --out reports/bench_probe.json
"""
import argparse, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import yaml, numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("--config", default="configs/sim2real/bench_xarm.yaml"); ap.add_argument("--out", default="reports/bench_probe.json")
a = ap.parse_args(); cfg = yaml.safe_load(open(a.config)); rep = {"time": time.time(), "arms": {}, "cameras": {}}
try:
    from xarm.wrapper import XArmAPI
    for arm, c in cfg["arms"].items():
        try:
            api = XArmAPI(c["ip"], is_radian=True, do_not_open=False)
            rep["arms"][arm] = {"ip": c["ip"], "connected": bool(api.connected), "version": api.version, "error_code": api.error_code, "warn_code": api.warn_code,
                                "state": api.state, "mode": api.mode, "q_rad": list(api.angles[:7]), "tcp_offset": list(api.tcp_offset), "collision_sensitivity": api.collision_sensitivity}
            api.disconnect()
        except Exception as e:
            rep["arms"][arm] = {"ip": c["ip"], "error": repr(e)}
except ImportError as e:
    rep["arms"] = {"error": f"xarm-python-sdk not installed: {e}"}
try:
    import pyrealsense2 as rs
    for d in rs.context().query_devices():
        s = d.get_info(rs.camera_info.serial_number)
        rep["cameras"][s] = {"name": d.get_info(rs.camera_info.name), "firmware": d.get_info(rs.camera_info.firmware_version),
                             "usb": d.get_info(rs.camera_info.usb_type_descriptor) if d.supports(rs.camera_info.usb_type_descriptor) else None}
        try:
            p = rs.pipeline(); cf = rs.config(); cf.enable_device(s); cf.enable_stream(rs.stream.depth, 848, 480, rs.format.z16, 15)
            p.start(cf)
            for _ in range(15): f = p.wait_for_frames(2000)
            dep = np.asanyarray(f.get_depth_frame().get_data()); rep["cameras"][s]["valid_depth"] = float((dep > 0).mean()); p.stop()
        except Exception as e:
            rep["cameras"][s]["stream_error"] = repr(e)
except ImportError as e:
    rep["cameras"] = {"error": f"pyrealsense2 not installed: {e}"}
Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(json.dumps(rep, indent=1, default=str)); print(json.dumps(rep, indent=1, default=str))
