"""Pre-launch and in-run GPU VRAM guard for camera-heavy Isaac captures on the laptop (pure parsing + decision logic;
the harness runs nvidia-smi / tasklist and passes the text in).

Pre-launch rule (pre-registered for outlet-v4): no other Isaac (kit.exe) process, no other compute/graphics app above
OTHER_APP_MB (where nvidia-smi can report it), and free VRAM >= MIN_FREE_MB. In-run: a sampler records used/free VRAM
every few seconds; the capture integrity screen (render-error windows) remains the voiding rule.
"""
from __future__ import annotations
import csv, io
from typing import Any, Dict, List

MIN_FREE_MB = 14000          # 16 GB card: an idle desktop leaves ~15.9 GB free; run 1 failed at ~12 GB used by one Isaac
OTHER_APP_MB = 512


def parse_gpu_query(text: str) -> Dict[str, int]:
    """nvidia-smi --query-gpu=memory.used,memory.free,memory.total --format=csv,noheader,nounits"""
    row = [x.strip() for x in text.strip().splitlines()[0].split(",")]
    used, free, total = (int(float(x)) for x in row[:3])
    return {"used_mb": used, "free_mb": free, "total_mb": total}


def parse_apps(text: str) -> List[Dict[str, Any]]:
    """nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits ('[N/A]' allowed)."""
    out = []
    for row in csv.reader(io.StringIO(text.strip())):
        if len(row) < 2:
            continue
        mem = row[2].strip() if len(row) > 2 else ""
        out.append({"pid": int(row[0]), "name": row[1].strip(), "used_mb": None if not mem or "N/A" in mem else int(float(mem))})
    return out


def prelaunch_decision(gpu: Dict[str, int], apps: List[Dict[str, Any]], kit_pids: List[int],
                       min_free_mb: int = MIN_FREE_MB, other_app_mb: int = OTHER_APP_MB) -> Dict[str, Any]:
    reasons = []
    if kit_pids:
        reasons.append(f"other_isaac_running:{sorted(kit_pids)}")
    if gpu["free_mb"] < min_free_mb:
        reasons.append(f"free_vram_{gpu['free_mb']}mb_below_{min_free_mb}")
    heavy = [a for a in apps if a["used_mb"] is not None and a["used_mb"] > other_app_mb]
    if heavy:
        reasons.append("other_gpu_apps:" + ",".join(f"{a['name'].split(chr(92))[-1]}={a['used_mb']}MB" for a in heavy))
    unknown = [a["name"].split("\\")[-1] for a in apps if a["used_mb"] is None]
    return {"launch": not reasons, "reasons": reasons, "gpu": gpu, "apps_unknown_vram": unknown}
