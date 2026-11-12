"""SAM 3 image-segmentation server for in-the-loop perception (e.g. the G1 tray grasp in tray_sim.py).

Runs in the isolated SAM 3 env (~/Dhruv/envs/sam3), holds one Sam3ImageSegmenter and answers requests over a local
multiprocessing.connection socket authenticated with the key in $SAM3_SERVER_KEY (never on the command line).
Request {"rgb": HxWx3 uint8, "concepts": [str]} -> {"dets": [{concept, score, box_xyxy, mask_bits, shape}], "latency_s"}.
Masks are np.packbits of the bool mask. Prints SAM3_READY <port> once the model is loaded."""
from __future__ import annotations

import argparse
import os
import sys
import time
from multiprocessing.connection import Listener

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from crossbot.perception.segmenter_sam3 import Sam3ImageSegmenter  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=18741)
    p.add_argument("--confidence", type=float, default=0.4)
    a = p.parse_args()
    key = os.environ.get("SAM3_SERVER_KEY", "").encode()
    if len(key) < 16:
        raise SystemExit("SAM3_SERVER_KEY (>= 16 chars) must be set in the environment")
    seg = Sam3ImageSegmenter(confidence=a.confidence)
    print(f"SAM3_READY {a.port} load_s={seg.load_s:.1f}", flush=True)
    with Listener(("127.0.0.1", a.port), authkey=key) as lst:
        while True:
            try:
                conn = lst.accept()
            except Exception as ex:      # failed handshake: keep serving
                print("accept failed:", type(ex).__name__, flush=True)
                continue
            with conn:
                while True:
                    try:
                        req = conn.recv()
                    except (EOFError, ConnectionResetError, OSError):
                        break
                    if req == "ping":
                        conn.send("pong"); continue
                    t = time.time()
                    try:
                        dets = seg.segment(np.asarray(req["rgb"], np.uint8), list(req["concepts"]))
                        out = [{"concept": d.concept, "score": d.score, "box_xyxy": d.box_xyxy,
                                "mask_bits": np.packbits(d.mask), "shape": d.mask.shape} for d in dets]
                        conn.send({"dets": out, "latency_s": time.time() - t})
                    except Exception as ex:
                        conn.send({"error": f"{type(ex).__name__}: {ex}"})


if __name__ == "__main__":
    main()
