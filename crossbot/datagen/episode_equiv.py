"""Recorded-episode equivalence check (collector-throughput B/C acceptance). Pure Python + numpy, no Isaac.

compare_episodes(a, b) compares two EpisodeWriter directories: the steps.jsonl rows (optionally ignoring fields that
legitimately differ between runs, e.g. t_wall) and every array in every frames/NNNNNN.npz (key set, order, dtype,
shape and raw bytes). npz FILE bytes are not compared by default: numpy writes the zip member mtime (1 s resolution),
so identical arrays saved in different seconds give different files; pass files=True to require identical file bytes
(only meaningful when both sides were written under a frozen clock)."""
from __future__ import annotations
import hashlib, json
from pathlib import Path
from typing import Any, Dict, Iterable, List
import numpy as np


def _rows(d: Path) -> List[Dict[str, Any]]:
    return [json.loads(l) for l in (d / "steps.jsonl").read_text().splitlines() if l.strip()]


def compare_episodes(a, b, ignore_row_keys: Iterable[str] = ("t_wall",), files: bool = False, max_diffs: int = 20) -> Dict[str, Any]:
    a, b = Path(a), Path(b); diffs: List[str] = []; ign = set(ignore_row_keys)
    ra, rb = _rows(a), _rows(b)
    if len(ra) != len(rb):
        diffs.append(f"steps: {len(ra)} vs {len(rb)} rows")
    for x, y in zip(ra, rb):
        xa = {k: v for k, v in x.items() if k not in ign}; ya = {k: v for k, v in y.items() if k not in ign}
        if json.dumps(xa, sort_keys=True) != json.dumps(ya, sort_keys=True):
            keys = sorted(k for k in set(xa) | set(ya) if xa.get(k) != ya.get(k))
            diffs.append(f"row {x.get('i')}: fields differ {keys}")
            if len(diffs) >= max_diffs:
                break
    fa = sorted((a / "frames").glob("*.npz")); fb = sorted((b / "frames").glob("*.npz"))
    if [p.name for p in fa] != [p.name for p in fb]:
        diffs.append(f"frame files: {len(fa)} vs {len(fb)}")
    n_arrays = 0; digest = hashlib.sha256()
    for pa, pb in zip(fa, fb):
        if len(diffs) >= max_diffs:
            break
        with np.load(pa) as za, np.load(pb) as zb:
            if list(za.files) != list(zb.files):
                diffs.append(f"{pa.name}: keys {za.files} vs {zb.files}"); continue
            for k in za.files:
                x, y = za[k], zb[k]; n_arrays += 1
                if x.dtype != y.dtype or x.shape != y.shape or x.tobytes() != y.tobytes():
                    nd = int(np.count_nonzero(x != y)) if x.shape == y.shape else -1
                    diffs.append(f"{pa.name}:{k} differs ({x.dtype}{x.shape} vs {y.dtype}{y.shape}, {nd} elements)")
                digest.update(k.encode()); digest.update(x.tobytes())
        if files and pa.read_bytes() != pb.read_bytes():
            diffs.append(f"{pa.name}: file bytes differ")
    return {"equal": not diffs, "steps": [len(ra), len(rb)], "frames": [len(fa), len(fb)], "arrays_compared": n_arrays,
            "array_sha256": digest.hexdigest(), "diffs": diffs}
