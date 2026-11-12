"""Client for tools/perception/sam3_server.py (numpy only; usable inside Isaac Sim's Python)."""
from __future__ import annotations

import os
import time
from multiprocessing.connection import Client
from typing import List, Sequence

import numpy as np

from .types import Detection2D


class Sam3Client:
    def __init__(self, port: int = 18741, key: str | None = None, timeout_s: float = 300.0):
        key = (key or os.environ.get("SAM3_SERVER_KEY", "")).encode()
        if len(key) < 16:
            raise RuntimeError("SAM3_SERVER_KEY is not set; start tools/perception/run_sam3_server.sh first")
        t0 = time.time(); last = None
        while time.time() - t0 < timeout_s:
            try:
                self.conn = Client(("127.0.0.1", port), authkey=key)
                self.conn.send("ping")
                if self.conn.recv() == "pong":
                    break
            except Exception as ex:
                last = ex; time.sleep(2.0)
        else:
            raise RuntimeError(f"SAM 3 server on port {port} not reachable: {last}")
        self.name = "sam3-image(server)"
        self.latency: List[float] = []

    def segment(self, rgb: np.ndarray, concepts: Sequence[str]) -> List[Detection2D]:
        self.conn.send({"rgb": np.ascontiguousarray(rgb[..., :3], np.uint8), "concepts": list(concepts)})
        r = self.conn.recv()
        if "error" in r:
            raise RuntimeError("SAM 3 server: " + r["error"])
        self.latency.append(float(r["latency_s"]))
        out = []
        for d in r["dets"]:
            h, w = d["shape"]
            m = np.unpackbits(d["mask_bits"])[: h * w].reshape(h, w).astype(bool)
            out.append(Detection2D(d["concept"], float(d["score"]), tuple(d["box_xyxy"]), m, None, None, self.name))
        return out
