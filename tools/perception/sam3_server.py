"""SAM 3 image-segmentation server for in-the-loop perception (e.g. the G1 tray grasp in tray_sim.py).

Runs in the isolated SAM 3 env (~/Dhruv/envs/sam3), holds one Sam3ImageSegmenter and answers requests over a local
multiprocessing.connection socket authenticated with the key in $SAM3_SERVER_KEY (never on the command line).
Request {"rgb": HxWx3 uint8, "concepts": [str]} -> {"dets": [{concept, score, box_xyxy, mask_bits, shape}], "latency_s"}.
Masks are np.packbits of the bool mask. Prints SAM3_READY <port> once the model is loaded.

A client that disconnects mid-request (closed socket, reset, broken pipe while the reply is sent) ends only that request and
its connection; the server logs it and keeps accepting (2026-11-28: a BrokenPipeError in conn.send killed :18741)."""
from __future__ import annotations

import argparse
import os
import sys
import time
from multiprocessing.connection import Listener

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

DISCONNECT = (EOFError, BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError)


def _log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _send(conn, obj) -> bool:
    """Send one reply; False when the client is gone (the request ends, the server does not)."""
    try:
        conn.send(obj)
        return True
    except DISCONNECT as ex:
        _log("client gone while sending the reply:", type(ex).__name__)
        return False


def handle(conn, seg) -> dict:
    """Serve one connection until the client closes it or disconnects. Never raises for client-side failures."""
    n = {"requests": 0, "replies": 0, "dropped": 0}
    while True:
        try:
            req = conn.recv()
        except DISCONNECT:
            break
        except Exception as ex:          # unreadable request (e.g. truncated pickle): drop this connection only
            _log("bad request, closing this connection:", type(ex).__name__)
            break
        n["requests"] += 1
        if req == "ping":
            ok = _send(conn, "pong")
        else:
            t = time.time()
            try:
                dets = seg.segment(np.asarray(req["rgb"], np.uint8), list(req["concepts"]))
                out = [{"concept": d.concept, "score": d.score, "box_xyxy": d.box_xyxy,
                        "mask_bits": np.packbits(d.mask), "shape": d.mask.shape} for d in dets]
                reply = {"dets": out, "latency_s": time.time() - t}
            except Exception as ex:      # segmentation failure: reported to this client only
                reply = {"error": f"{type(ex).__name__}: {ex}"}
            ok = _send(conn, reply)
        if ok:
            n["replies"] += 1
        else:
            n["dropped"] += 1
            break
    return n


def serve(listener, seg) -> None:
    while True:
        try:
            conn = listener.accept()
        except Exception as ex:          # failed handshake or a client that vanished during it: keep serving
            _log("accept failed:", type(ex).__name__)
            continue
        try:
            n = handle(conn, seg)
            if n["dropped"]:
                _log("connection ended mid-request:", n)
        except Exception as ex:          # last resort: one connection never takes the server down
            _log("connection handler error:", type(ex).__name__, ex)
        finally:
            try:
                conn.close()
            except Exception:
                pass


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=18741)
    p.add_argument("--confidence", type=float, default=0.4)
    a = p.parse_args()
    key = os.environ.get("SAM3_SERVER_KEY", "").encode()
    if len(key) < 16:
        raise SystemExit("SAM3_SERVER_KEY (>= 16 chars) must be set in the environment")
    from crossbot.perception.segmenter_sam3 import Sam3ImageSegmenter
    seg = Sam3ImageSegmenter(confidence=a.confidence)
    print(f"SAM3_READY {a.port} load_s={seg.load_s:.1f}", flush=True)
    with Listener(("127.0.0.1", a.port), authkey=key) as lst:
        serve(lst, seg)


if __name__ == "__main__":
    main()
