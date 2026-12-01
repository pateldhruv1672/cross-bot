"""Client for tools/perception/sam3_server.py (numpy only; usable inside Isaac Sim's Python).

The SAM 3 server serves ONE client at a time (it accepts the next connection only after the current one closes). A client
that kept its connection for a whole run therefore monopolised the server: the cafe run held both :18741 and :18742 and the
G1 Spark tray test could not start (2026-11-27). Default is now one connection PER REQUEST: connect, authenticate, send,
receive, close, so other runs get the server between requests. Every step has a deadline:
  * connect_timeout_s: TCP connect and the server's authentication challenge (no challenge = the server is busy with another
    client or unreachable) -> Sam3Busy;
  * read_timeout_s: the answer to a request -> TimeoutError (the connection is closed, never left half-read).
persistent=True (or CROSSBOT_SAM3_PERSISTENT=1) keeps the old single long-lived connection, with the same deadlines.
"""
from __future__ import annotations

import os
import socket
import time
from multiprocessing.connection import Connection, answer_challenge, deliver_challenge
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .types import Detection2D


KEY_FILE = Path.home() / ".config" / "crossbot" / "sam3_server.key"   # owner-only key file (Go2, xArm station, G1 station pickup)


def resolve_key(key: Optional[str] = None) -> Tuple[str, str]:
    """(key, source) for the SAM 3 server, same convention for every robot: an explicit key, else $SAM3_SERVER_KEY, else the
    owner-only key file. The key value is never logged; only its source ("argument" / "env" / "key_file" / "missing") is."""
    if key:
        return key, "argument"
    if os.environ.get("SAM3_SERVER_KEY"):
        return os.environ["SAM3_SERVER_KEY"], "env"
    try:
        if KEY_FILE.exists():
            v = KEY_FILE.read_text().strip()
            if v:
                return v, "key_file"
    except OSError:
        pass
    return "", "missing"


def key_available() -> bool:
    """Kit-free preflight: a key of usable length can be resolved (value not returned)."""
    return len(resolve_key()[0]) >= 16


class Sam3Busy(TimeoutError):
    """The server did not start the authentication handshake in time: another client holds it, or it is unreachable."""


class Sam3Client:
    def __init__(self, port: int = 18741, key: str | None = None, timeout_s: float = 300.0, persistent: Optional[bool] = None,
                 read_timeout_s: Optional[float] = None, connect_timeout_s: Optional[float] = None, host: str = "127.0.0.1"):
        key, self.key_source = resolve_key(key)
        key = key.encode()
        if len(key) < 16:
            raise RuntimeError(f"SAM 3 key not found (source {self.key_source}): set SAM3_SERVER_KEY or create {KEY_FILE} "
                               "(the key the server was started with, tools/perception/run_sam3_server.sh)")
        self._key, self.port, self.host = key, int(port), host
        self.persistent = (os.environ.get("CROSSBOT_SAM3_PERSISTENT") == "1") if persistent is None else bool(persistent)
        self.read_timeout_s = float(read_timeout_s if read_timeout_s is not None else os.environ.get("CROSSBOT_SAM3_READ_TIMEOUT_S", "60"))
        self.connect_timeout_s = float(connect_timeout_s if connect_timeout_s is not None else os.environ.get("CROSSBOT_SAM3_CONNECT_TIMEOUT_S", "10"))
        self.conn: Optional[Connection] = None      # the open connection (persistent mode, or while a request is in flight)
        self.name = "sam3-image(server)"
        self.latency: List[float] = []
        self.requests = 0
        t0 = time.time(); last = None
        while True:                                  # reachability check (old behaviour: wait up to timeout_s for the server)
            try:
                if self._call("ping", min(self.read_timeout_s, 30.0)) == "pong":
                    break
                last = RuntimeError("unexpected ping answer")
            except Exception as ex:
                last = ex
            if time.time() - t0 + 2.0 >= timeout_s:
                raise RuntimeError(f"SAM 3 server on port {port} not reachable: {type(last).__name__}: {last}")
            time.sleep(2.0)

    # ---- transport
    def _open(self) -> Connection:
        try:
            sock = socket.create_connection((self.host, self.port), timeout=self.connect_timeout_s)
        except socket.timeout as ex:                 # full accept backlog (busy server) or an unreachable host
            raise Sam3Busy(f"SAM 3 :{self.port}: TCP connect timed out after {self.connect_timeout_s:.0f} s (server busy with another "
                           f"client or unreachable)") from ex
        sock.settimeout(None)                        # Connection needs a blocking socket; deadlines come from poll()
        c = Connection(sock.detach())
        try:
            if not c.poll(self.connect_timeout_s):  # the server sends its challenge only once it has accepted us
                raise Sam3Busy(f"SAM 3 :{self.port}: no handshake in {self.connect_timeout_s:.0f} s (the server serves one client at a "
                               f"time; another client may hold it)")
            answer_challenge(c, self._key)
            deliver_challenge(c, self._key)
        except BaseException:
            c.close()
            raise
        return c

    def close(self) -> None:
        c, self.conn = self.conn, None
        if c is not None:
            try:
                c.close()
            except Exception:
                pass

    def _call(self, obj, read_timeout_s: Optional[float] = None):
        c = self.conn if (self.persistent and self.conn is not None) else self._open()
        self.conn = c
        ok = False
        try:
            c.send(obj)
            if not c.poll(read_timeout_s or self.read_timeout_s):
                raise TimeoutError(f"SAM 3 :{self.port}: no answer in {read_timeout_s or self.read_timeout_s:.0f} s")
            r = c.recv()
            ok = True
            return r
        finally:
            self.requests += 1
            if not (self.persistent and ok):         # per-request mode, or a failed persistent connection: release the server
                self.close()

    def provenance(self) -> dict:
        """Where this client's detections come from, for results and journals (no key value)."""
        return {"service": "sam3-image(server)", "host": self.host, "port": self.port, "key_source": self.key_source,
                "requests": self.requests, "mean_latency_s": round(sum(self.latency) / len(self.latency), 3) if self.latency else None}

    # ---- API (unchanged)
    def segment(self, rgb: np.ndarray, concepts: Sequence[str]) -> List[Detection2D]:
        r = self._call({"rgb": np.ascontiguousarray(rgb[..., :3], np.uint8), "concepts": list(concepts)})
        if "error" in r:
            raise RuntimeError("SAM 3 server: " + r["error"])
        self.latency.append(float(r["latency_s"]))
        out = []
        for d in r["dets"]:
            h, w = d["shape"]
            m = np.unpackbits(d["mask_bits"])[: h * w].reshape(h, w).astype(bool)
            out.append(Detection2D(d["concept"], float(d["score"]), tuple(d["box_xyxy"]), m, None, None, self.name))
        return out

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
