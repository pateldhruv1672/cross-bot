"""Label-free GPU/render screening of a pilot Isaac run (go2nav, fixed before live9 was launched).

Rule (decided before looking at any live9-package outcome; depends only on the run's own logs and recorder counts,
never on navigation results or success labels):
  VOID the whole run if ANY of
    1. a stdout/stderr line matches GPU_ERROR (GPU out-of-memory, Vulkan/CUDA allocation or device-lost errors,
       RTX renderer/sensor errors), anywhere from launch to exit;
    2. the recorder dropped frames (summary.frames_dropped non-empty);
    3. a lidar recorded fewer scans than floor(10 Hz x sim_seconds) - 1.
  A voided run's sensor-derived evidence (scan transport/gaps, SLAM error, Nav2 behaviour, arrival) is not used;
  it is reported as voided with the matching lines/counts. No partial salvage, no re-labelling.

    python tools/pilot/gpu_screen.py RUN_DIR [RUN_DIR ...] --logs-dir DIR --out screen.json
"""
from __future__ import annotations

import argparse, json, math, os, re, sys

GPU_ERROR = re.compile(r"out of gpu memory|out of memory|error_out_of_device_memory|error_out_of_host_memory|vkallocatememory failed"
                       r"|vk_error|device_lost|devicelost|cuda error|cudaerror|rtxsensor|\[error\] \[omni\.rtx|\[error\] \[omni\.sensors"
                       r"|\[error\] \[omni\.hydra|\[error\] \[rtx\.", re.I)


def screen(log_texts, summary):
    hits = [ln.strip()[:240] for t in log_texts for ln in t.splitlines() if GPU_ERROR.search(ln)]
    timing = summary.get("timing", {})
    sim_s = float(timing.get("sim_seconds", 0.0))
    need = max(0, int(math.floor(10.0 * sim_s)) - 1)
    lid = {k: v.get("scans") for k, v in (summary.get("lidar") or {}).items() if isinstance(v, dict)}
    short = {k: n for k, n in lid.items() if n is None or n < need}
    dropped = summary.get("frames_dropped") or {}
    reasons = []
    if hits:
        reasons.append(f"{len(hits)} GPU/render error line(s)")
    if dropped:
        reasons.append(f"frames dropped {dropped}")
    if short:
        reasons.append(f"lidar scans below {need}: {short}")
    return {"void": bool(reasons), "reasons": reasons, "gpu_error_lines": len(hits), "first_lines": hits[:5],
            "frames_dropped": dropped, "lidar_scans": lid, "lidar_scans_required": need,
            "sim_seconds": sim_s, "rtf": timing.get("real_time_factor")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--logs-dir", required=True, help="directory with <run>.stdout.log / <run>.stderr.log")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {}
    for r in a.runs:
        name = os.path.basename(r.rstrip("/\\"))
        texts = []
        for ext in ("stdout", "stderr"):
            p = os.path.join(a.logs_dir, f"{name}.{ext}.log")
            texts.append(open(p, encoding="utf-8", errors="replace").read() if os.path.exists(p) else "")
        summary = json.load(open(os.path.join(r, "summary.json")))
        res[name] = screen(texts, summary)
    json.dump({"rule": __doc__.split("Rule")[1].split("python tools")[0].strip(), "runs": res}, open(a.out, "w"), indent=1)
    print(json.dumps({k: (v["void"], v["reasons"]) for k, v in res.items()}))


if __name__ == "__main__":
    main()
