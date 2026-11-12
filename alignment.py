"""Depth-to-colour alignment, identical to alignment.cpp (librealsense align.cpp specialisation).
Uses the compiled library when present (libalignment.so / alignment.dll), else an exact NumPy port, so the same
code runs on the DGX Spark (Linux aarch64) and the RTX laptop (Windows) without a compiler."""
import ctypes, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
_lib = None
for name in (['alignment.dll'] if sys.platform == 'win32' else ['libalignment.so']):
    p = ROOT / name
    if p.exists():
        try:
            _lib = ctypes.CDLL(str(p)).align_depth_mm
            _lib.argtypes = [np.ctypeslib.ndpointer(dtype=np.uint16, flags='C_CONTIGUOUS'), np.ctypeslib.ndpointer(dtype=np.uint16, flags='C_CONTIGUOUS'),
                             ctypes.c_int, ctypes.c_int, np.ctypeslib.ndpointer(dtype=np.float32, flags='C_CONTIGUOUS'),
                             np.ctypeslib.ndpointer(dtype=np.float32, flags='C_CONTIGUOUS'), ctypes.c_float]
        except OSError:
            _lib = None
BACKEND = 'c' if _lib is not None else 'numpy'


def align_numpy(src, w, h, kd, kc, tx):
    """Exact port: float32 maths, C truncation toward zero, rectangular footprint, nearest depth wins."""
    src = np.asarray(src, dtype=np.uint16).reshape(h, w)
    ys, xs = np.nonzero(src)
    d = src[ys, xs]
    f32 = np.float32
    z = d.astype(f32) * f32(.001)
    xf, yf = xs.astype(f32), ys.astype(f32)
    half = f32(.5)
    def trunc(v): return np.trunc(v).astype(np.int64)
    x0 = trunc(kc[0] * ((xf - half - kd[2]) / kd[0] - f32(tx) / z) + kc[2] + half)
    x1 = trunc(kc[0] * ((xf + half - kd[2]) / kd[0] - f32(tx) / z) + kc[2] + half)
    y0 = trunc(kc[1] * (yf - half - kd[3]) / kd[1] + kc[3] + half)
    y1 = trunc(kc[1] * (yf + half - kd[3]) / kd[1] + kc[3] + half)
    ok = ~((x0 < 0) | (y0 < 0) | (x1 >= w) | (y1 >= h))
    x0, x1, y0, y1, d = x0[ok], x1[ok], y0[ok], y1[ok], d[ok]
    out = np.full(h * w, 65535, dtype=np.uint16)
    if d.size:
        for dy in range(int((y1 - y0).max()) + 1):
            for dx in range(int((x1 - x0).max()) + 1):
                m = (y0 + dy <= y1) & (x0 + dx <= x1)
                np.minimum.at(out, (y0[m] + dy) * w + (x0[m] + dx), d[m])
    out[out == 65535] = 0
    return out.reshape(h, w)


def align_depth_mm(src, w, h, kd, kc, tx):
    kd = np.ascontiguousarray(kd, dtype=np.float32); kc = np.ascontiguousarray(kc, dtype=np.float32)
    if _lib is not None:
        out = np.zeros((h, w), dtype=np.uint16)
        _lib(np.ascontiguousarray(src, dtype=np.uint16), out, w, h, kd, kc, float(tx))
        return out
    return align_numpy(src, w, h, kd, kc, tx)
