"""Capture integrity screen (label-free): which recorded viewpoint bursts may be used.

A burst (frames sharing a viewpoint_id) is VOID if
  * it is incomplete (< 6 frames, e.g. the run was stopped mid-burst), or
  * any renderer GPU-memory / allocation error was logged by the capture process within
    [first frame wall time - 2 s, last frame wall time + 2 s].
Void bursts are excluded from BOTH candidate selection and held-out scoring. The rule uses only the capture's own logs
and timestamps (no labels, no detections) and is committed before any SAM 3 call or scoring on the capture.

  python tools/perception/capture_integrity.py --episode E --err-log L --out integrity.json
"""
from __future__ import annotations
import argparse, datetime, json, re
from pathlib import Path

ERR_PATTERNS = ("OUT_OF_DEVICE_MEMORY", "Failed to allocate", "Out of GPU memory", "vkAllocateMemory failed",
                "Texture creation failed", "multiTickRateRender() returned null")
PAD_S = 2.0
BURST = 6


def error_times(lines):
    out = []
    for l in lines:
        if any(p in l for p in ERR_PATTERNS):
            m = re.match(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ)", l)
            if m:
                out.append(datetime.datetime.strptime(m.group(1), "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=datetime.timezone.utc).timestamp())
    return sorted(out)


def screen(steps, err_ts, pad=PAD_S, burst=BURST):
    bursts = {}
    for s in steps:
        pv = s.get("perception_validation") or {}
        v = pv.get("viewpoint_id")
        if v is None:
            continue
        b = bursts.setdefault(v, {"set": pv.get("set"), "frames": [], "t": []})
        b["frames"].append(s["i"]); b["t"].append(float(s["t_wall"]))
    out = {}
    for v, b in bursts.items():
        lo, hi = min(b["t"]) - pad, max(b["t"]) + pad          # seconds resolution of the log: whole-second stamps
        hits = [t for t in err_ts if lo - 1.0 <= t <= hi]
        reasons = []
        if len(b["frames"]) < burst:
            reasons.append(f"incomplete_burst_{len(b['frames'])}_of_{burst}")
        if hits:
            reasons.append(f"render_gpu_memory_errors_{len(hits)}")
        out[v] = {"set": b["set"], "frames": b["frames"], "valid": not reasons, "reasons": reasons}
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--episode", required=True); ap.add_argument("--err-log", required=True)
    ap.add_argument("--out", required=True); a = ap.parse_args()
    steps = [json.loads(l) for l in open(Path(a.episode) / "steps.jsonl")]
    res = screen(steps, error_times(open(a.err_log, encoding="utf-8", errors="replace").read().splitlines()))
    summ = {s_: {"valid": sum(r["valid"] for r in res.values() if r["set"] == s_),
                 "void": sorted(k for k, r in res.items() if r["set"] == s_ and not r["valid"])} for s_ in ("train", "heldout")}
    Path(a.out).write_text(json.dumps({"schema": "crossbot-perception/capture-integrity-v1", "rule": __doc__.split("\n\n")[0],
                                       "pad_s": PAD_S, "summary": summ, "viewpoints": res}, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
