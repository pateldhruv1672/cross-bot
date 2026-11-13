"""Pre-launch VRAM guard, 5 s VRAM sampler and label-free render-OOM log screen for Isaac launchers (issue #68).

Stdlib only (runs under Isaac's python.bat, the Spark venv and plain CPython). No GPU is needed to import or test it:
every nvidia-smi / process query goes through an injectable `run` callable.

Policy (configs/gpu/vram_guard.json, pre-registered in docs/evidence/issue68_render_oom/PREREG.md):
  * discrete GPU with VRAM reporting: refuse launch when free VRAM < the profile's min_free_mb (RTX 5080 Laptop:
    14000 MB), when another Isaac (kit) process is running on an `exclusive` profile, or when another GPU app reports
    more than other_app_mb;
  * unified-memory GPUs (DGX Spark GB10: nvidia-smi memory fields are "[N/A]"/"Not Supported") cannot be checked
    here: the decision is recorded as `vram_unsupported` and the launch is allowed (Spark uses MemAvailable +
    systemd MemoryMax and the slot registry instead);
  * CROSSBOT_VRAM_GUARD=off bypasses the refusal (recorded as bypass=true in the decision file), never silently.

Sampler: utc, used_mb, free_mb, total_mb, util_pct every `period_s` (default 5 s) to a CSV beside the run logs.
Screen: render GPU-memory error lines (same patterns as tools/perception/capture_integrity.py) grouped into bursts.
"""
from __future__ import annotations

import csv
import datetime as _dt
import io
import json
import os
import platform
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

REPO = Path(__file__).resolve().parents[2]
POLICY_FILE = REPO / "configs" / "gpu" / "vram_guard.json"
OOM_PATTERNS = ("OUT_OF_DEVICE_MEMORY", "Failed to allocate", "Out of GPU memory", "vkAllocateMemory failed",
                "Texture creation failed", "Buffer creation failed")
_TS = re.compile(r"^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?Z)")
Runner = Callable[[Sequence[str]], str]


def _default_run(cmd: Sequence[str]) -> str:
    try:
        return subprocess.run(list(cmd), capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def _num(s: str) -> Optional[int]:
    s = (s or "").strip()
    if not s or "N/A" in s or "Not Supported" in s or "[" in s:
        return None
    try:
        return int(float(s))
    except ValueError:
        return None


# ------------------------------------------------------------------ parsing -------------------------------------------
def parse_gpu_query(text: str) -> Dict[str, Any]:
    """`nvidia-smi --query-gpu=name,memory.used,memory.free,memory.total,utilization.gpu --format=csv,noheader,nounits`.
    First GPU line. Missing/unsupported memory fields become None (unified memory)."""
    lines = [l for l in (text or "").strip().splitlines() if l.strip()]
    if not lines:
        return {"name": None, "used_mb": None, "free_mb": None, "total_mb": None, "util_pct": None, "available": False}
    row = [x.strip() for x in next(csv.reader(io.StringIO(lines[0])))]
    row += [""] * (5 - len(row))
    return {"name": row[0] or None, "used_mb": _num(row[1]), "free_mb": _num(row[2]), "total_mb": _num(row[3]),
            "util_pct": _num(row[4]), "available": True}


def parse_apps(text: str) -> List[Dict[str, Any]]:
    """`nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits`."""
    out = []
    for row in csv.reader(io.StringIO((text or "").strip())):
        if len(row) < 2 or not row[0].strip().isdigit():
            continue
        out.append({"pid": int(row[0]), "name": row[1].strip(), "used_mb": _num(row[2]) if len(row) > 2 else None})
    return out


def parse_kit_pids(text: str, windows: bool) -> List[int]:
    """Windows: `tasklist /FI "IMAGENAME eq kit.exe" /FO CSV /NH`; Linux: `ps -eo pid=,comm=` (comm == kit)."""
    pids = []
    for line in (text or "").strip().splitlines():
        if windows:
            row = next(csv.reader(io.StringIO(line)), [])
            if len(row) > 1 and row[0].lower() == "kit.exe" and row[1].strip().isdigit():
                pids.append(int(row[1]))
        else:
            parts = line.split(None, 1)
            if len(parts) == 2 and parts[0].isdigit() and parts[1].strip() in ("kit", "kit.exe"):
                pids.append(int(parts[0]))
    return pids


# ------------------------------------------------------------------ policy --------------------------------------------
def load_policy(path: Path = POLICY_FILE) -> Dict[str, Any]:
    return json.loads(Path(path).read_text())


def profile_for(gpu_name: Optional[str], policy: Dict[str, Any]) -> Dict[str, Any]:
    for p in policy["profiles"]:
        if gpu_name and re.search(p["match"], gpu_name):
            return p
    return policy["default"]


def decide(gpu: Dict[str, Any], apps: List[Dict[str, Any]], kit_pids: List[int], profile: Dict[str, Any],
           self_pids: Iterable[int] = ()) -> Dict[str, Any]:
    """Pure decision. Returns {launch, status, reasons, ...}."""
    reasons: List[str] = []
    others = [p for p in kit_pids if p not in set(self_pids)]
    if not gpu.get("available"):
        return {"launch": True, "status": "no_nvidia_smi", "reasons": ["nvidia-smi unavailable: VRAM not checked"],
                "gpu": gpu, "profile": profile.get("id"), "other_kit_pids": others}
    if profile.get("exclusive") and others:
        reasons.append(f"other_isaac_running:{sorted(others)}")
    if gpu.get("free_mb") is None:
        status = "vram_unsupported"
        note = "free VRAM not reported (unified memory): VRAM threshold not checked"
        return {"launch": not reasons, "status": "refused" if reasons else status, "reasons": reasons + [note],
                "gpu": gpu, "profile": profile.get("id"), "other_kit_pids": others}
    thr = profile.get("min_free_mb")
    if thr is None and profile.get("min_free_fraction") and gpu.get("total_mb"):
        thr = int(profile["min_free_fraction"] * gpu["total_mb"])
    if thr is not None and gpu["free_mb"] < thr:
        reasons.append(f"free_vram_{gpu['free_mb']}mb_below_{thr}")
    lim = profile.get("other_app_mb")
    heavy = [a for a in apps if lim is not None and a.get("used_mb") is not None and a["used_mb"] > lim
             and a["pid"] not in set(self_pids)]
    if heavy:
        reasons.append("other_gpu_apps:" + ",".join(_base(a["name"]) + "=" + str(a["used_mb"]) + "MB" for a in heavy))
    return {"launch": not reasons, "status": "ok" if not reasons else "refused", "reasons": reasons, "gpu": gpu,
            "profile": profile.get("id"), "min_free_mb": thr, "other_kit_pids": others,
            "apps_unknown_vram": [_base(a["name"]) for a in apps if a.get("used_mb") is None]}


def query(run: Runner = _default_run, windows: Optional[bool] = None) -> Dict[str, Any]:
    windows = (platform.system() == "Windows") if windows is None else windows
    gpu = parse_gpu_query(run(["nvidia-smi", "--query-gpu=name,memory.used,memory.free,memory.total,utilization.gpu",
                               "--format=csv,noheader,nounits"]))
    apps = parse_apps(run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"]))
    kit = parse_kit_pids(run(["tasklist", "/FI", "IMAGENAME eq kit.exe", "/FO", "CSV", "/NH"]) if windows
                         else run(["ps", "-eo", "pid=,comm="]), windows)
    return {"gpu": gpu, "apps": apps, "kit_pids": kit}


def prelaunch(launcher: str, run: Runner = _default_run, policy: Optional[Dict[str, Any]] = None,
              windows: Optional[bool] = None, env: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    env = os.environ if env is None else env
    policy = policy or load_policy()
    q = query(run, windows)
    prof = profile_for(q["gpu"].get("name"), policy)
    d = decide(q["gpu"], q["apps"], q["kit_pids"], prof, self_pids=[os.getpid()])
    d.update({"launcher": launcher, "utc": _utc(), "host": platform.node(), "policy_sha": _policy_sha(policy)})
    if not d["launch"] and str(env.get("CROSSBOT_VRAM_GUARD", "")).lower() in ("off", "0", "false"):
        d["launch"] = True; d["bypass"] = True; d["status"] = "bypassed"
    return d


def enforce(launcher: str, out_dir: Optional[str] = None, run: Runner = _default_run, policy=None, windows=None,
            env=None, sample: bool = True, period_s: Optional[float] = None) -> Dict[str, Any]:
    """Launcher hook: write <out_dir>/vram_precheck.json, refuse (SystemExit 3) or start the sampler thread.
    Call BEFORE SimulationApp(...)."""
    env = os.environ if env is None else env
    out = Path(out_dir or env.get("CROSSBOT_VRAM_LOG_DIR") or (REPO / "runs" / "vram_guard" / f"{launcher}_{_stamp()}"))
    out.mkdir(parents=True, exist_ok=True)
    d = prelaunch(launcher, run, policy, windows, env)
    (out / "vram_precheck.json").write_text(json.dumps(d, indent=1))
    print("VRAM_GUARD " + json.dumps({k: d.get(k) for k in ("launcher", "launch", "status", "reasons")}), flush=True)
    if not d["launch"]:
        raise SystemExit(3)
    if sample and d["status"] not in ("no_nvidia_smi",):
        pol = policy or load_policy()
        s = VramSampler(out / "vram.csv", period_s or float(pol.get("sampler_period_s", 5.0)), run=run)
        s.start(); d["sampler"] = str(out / "vram.csv")
    return d


# ------------------------------------------------------------------ sampler -------------------------------------------
class VramSampler:
    """Background thread: one CSV row per period. stop() joins; daemon so it never keeps a launcher alive."""

    HEADER = ["utc", "used_mb", "free_mb", "total_mb", "util_pct"]

    def __init__(self, path, period_s: float = 5.0, run: Runner = _default_run,
                 alive: Optional[Callable[[], bool]] = None, clock: Callable[[], str] = None):
        self.path, self.period, self.run, self.alive = Path(path), float(period_s), run, alive
        self.clock = clock or _utc
        self._stop = threading.Event(); self.rows = 0
        self._t = threading.Thread(target=self._loop, name="vram-sampler", daemon=True)

    def sample_once(self, w) -> None:
        g = parse_gpu_query(self.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.free,memory.total,utilization.gpu",
                                      "--format=csv,noheader,nounits"]))
        w.writerow([self.clock(), g["used_mb"], g["free_mb"], g["total_mb"], g["util_pct"]]); self.rows += 1

    def _loop(self) -> None:
        new = not self.path.exists()
        with open(self.path, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(self.HEADER)
            while not self._stop.is_set():
                if self.alive is not None and not self.alive():
                    break
                self.sample_once(w); f.flush()
                self._stop.wait(self.period)

    def start(self) -> "VramSampler":
        self._t.start(); return self

    def stop(self, timeout: float = 10.0) -> None:
        self._stop.set(); self._t.join(timeout)


# ------------------------------------------------------------------ screening / analysis ------------------------------
def _parse_ts(s: str) -> float:
    s = s.rstrip("Z")
    fmt = "%Y-%m-%dT%H:%M:%S.%f" if "." in s else "%Y-%m-%dT%H:%M:%S"
    return _dt.datetime.strptime(s, fmt).replace(tzinfo=_dt.timezone.utc).timestamp()


def screen_log(lines: Iterable[str], gap_s: float = 20.0) -> Dict[str, Any]:
    """Label-free: timestamps of render GPU-memory error lines, grouped into bursts (gap > gap_s starts a new one)."""
    ts = []
    for l in lines:
        if any(p in l for p in OOM_PATTERNS):
            m = _TS.match(l)
            if m:
                ts.append(_parse_ts(m.group(1)))
    ts.sort(); bursts: List[List[float]] = []
    for t in ts:
        if bursts and t - bursts[-1][1] <= gap_s:
            bursts[-1][1] = t; bursts[-1][2] += 1
        else:
            bursts.append([t, t, 1])
    return {"n_errors": len(ts), "bursts": [{"start": a, "end": b, "n": n} for a, b, n in bursts]}


def read_vram_csv(path) -> List[Dict[str, Any]]:
    rows = []
    for r in csv.DictReader(open(path)):
        u = _num(r.get("used_mb", ""))
        if u is None:
            continue
        rows.append({"t": _parse_ts(r["utc"]), "used_mb": u, "free_mb": _num(r.get("free_mb", "")), "total_mb": _num(r.get("total_mb", ""))})
    return rows


def _median(v):
    v = sorted(v); n = len(v)
    return None if not n else (v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2)


def analyze(samples: List[Dict[str, Any]], screen: Dict[str, Any], crit: Dict[str, Any]) -> Dict[str, Any]:
    """Pre-registered growth-vs-spike classification (see PREREG.md). samples: t, used_mb; screen: screen_log()."""
    if len(samples) < 3:
        return {"verdict": "insufficient_samples", "n": len(samples)}
    t0 = samples[0]["t"]; w = crit["baseline_window_s"]
    base = []
    for s in samples:                                    # rolling minimum over the trailing window = baseline
        win = [x["used_mb"] for x in samples if s["t"] - w <= x["t"] <= s["t"]]
        base.append(min(win))
    warm = [b for s, b in zip(samples, base) if s["t"] - t0 >= crit["warmup_s"]]
    growth = (warm[-1] - warm[0]) if len(warm) >= 2 else 0
    spikes = []; cur = None
    for s, b in zip(samples, base):
        hi = s["used_mb"] - b >= crit["spike_excess_mb"]
        if hi and cur is None:
            cur = {"start": s["t"], "end": s["t"], "peak_mb": s["used_mb"], "base_mb": b}
        elif hi:
            cur["end"] = s["t"]; cur["peak_mb"] = max(cur["peak_mb"], s["used_mb"])
        elif cur is not None:
            cur["returned_to_mb"] = s["used_mb"]; spikes.append(cur); cur = None
    if cur is not None:
        spikes.append(cur)
    pad = crit["burst_spike_pad_s"]
    in_spike = sum(1 for b in screen["bursts"] if any(sp["start"] - pad <= b["start"] <= sp["end"] + pad for sp in spikes))
    nb = len(screen["bursts"])
    frac = (in_spike / nb) if nb else None
    returned = [sp for sp in spikes if sp.get("returned_to_mb") is not None and sp["returned_to_mb"] - sp["base_mb"] <= crit["return_within_mb"]]
    starts = [b["start"] for b in screen["bursts"]]
    gaps = [round(b - a, 1) for a, b in zip(starts, starts[1:])]
    if growth >= crit["growth_confirm_mb"] and (warm[-1] >= crit["growth_confirm_level_mb"]):
        verdict = "growth_confirmed"
    elif growth < crit["growth_refute_mb"] and nb and frac is not None and frac >= crit["burst_in_spike_frac"]:
        verdict = "growth_refuted_spikes"
    elif growth < crit["growth_refute_mb"] and nb == 0:
        verdict = "growth_refuted_no_oom"
    else:
        verdict = "inconclusive"
    return {"verdict": verdict, "n_samples": len(samples), "duration_s": round(samples[-1]["t"] - t0, 1),
            "median_used_mb": _median([s["used_mb"] for s in samples]), "peak_used_mb": max(s["used_mb"] for s in samples),
            "baseline_first_mb": warm[0] if warm else None, "baseline_last_mb": warm[-1] if warm else None,
            "baseline_growth_mb": growth, "n_spikes": len(spikes), "n_spikes_returned": len(returned),
            "spikes": [{"start_s": round(sp["start"] - t0, 1), "dur_s": round(sp["end"] - sp["start"], 1), "peak_mb": sp["peak_mb"],
                        "base_mb": sp["base_mb"], "returned_to_mb": sp.get("returned_to_mb")} for sp in spikes],
            "n_bursts": nb, "bursts_in_spike": in_spike, "burst_in_spike_frac": frac, "burst_interarrival_s": gaps,
            "max_sample_gap_s": round(max(b["t"] - a["t"] for a, b in zip(samples, samples[1:])), 1)}


def _base(name: str) -> str:
    return re.split(r"[\\/]", name or "")[-1]


def _utc() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _stamp() -> str:
    return _dt.datetime.now().strftime("%Y%m%d_%H%M%S")


def _policy_sha(policy) -> str:
    import hashlib
    return hashlib.sha256(json.dumps(policy, sort_keys=True).encode()).hexdigest()[:16]
