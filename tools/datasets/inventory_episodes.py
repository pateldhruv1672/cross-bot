#!/usr/bin/env python3
"""Read-only inventory of recorded episodes for the skill-first dataset: manifest hashes, station (LF-normalised setup
hash), actions, clock, gate, phases, offline skill verifier, and a class: usable_for_training (candidate with listed
blockers) | diagnostic_only | failure_library | unusable. Nothing is modified or deleted.

  python tools/datasets/inventory_episodes.py --out inv.jsonl ROOT [ROOT ...]
"""
import argparse, ctypes, hashlib, json, sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from crossbot.datasets.lerobot_export import load_episode, gate_episode, sim_time, first_frame_discontinuity   # noqa: E402
from crossbot.datasets import skills as SK                                                                  # noqa: E402
from crossbot.hal.episode import validate_episode                                                           # noqa: E402

KEEP = ("schema", "robot", "task", "variant", "split", "seed", "index", "attempt", "target_source", "expert", "expert_type", "record_hz",
        "created", "instruction", "requires_lid", "excluded_from_training", "evaluation_only", "diagnostic", "purpose", "collision_world_source")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def inspect(d: Path) -> dict:
    rec = {"path": str(d), "run": d.parent.name, "name": d.name}
    meta = json.loads((d / "meta.json").read_text())
    rec.update({k: meta[k] for k in KEEP if k in meta})
    rec["version_fields"] = {k: meta[k] for k in meta if any(s in k.lower() for s in ("commit", "git", "code_version"))}
    st = meta.get("station") or {}
    rec["station"] = st
    sf = Path(st.get("setup_file", "")) if st.get("setup_file") else None
    rec["setup_sha_lf"] = None
    if sf and sf.exists():
        raw = sf.read_bytes()
        if hashlib.sha256(raw).hexdigest()[:16] == st.get("setup_sha256"):     # same bytes as at record time
            rec["setup_sha_lf"] = SK.setup_sha_lf(st, raw)
    if rec["setup_sha_lf"] is None and st.get("setup_sha256") == SK.FINAL_STATION_SETUP_SHA:
        rec["setup_sha_lf"] = SK.FINAL_STATION_SETUP_SHA
    rec["goal"] = (meta.get("scene") or {}).get("goal")
    rec["cup_fill"] = (meta.get("cup_asset") or {}).get("fill")
    mp = d / "manifest.json"
    if mp.exists():
        man = json.loads(mp.read_text())
        rec["manifest"] = {k: man.get(k) for k in ("outcome", "success", "failure_mode", "frames", "writer_error", "total_bytes", "serving")}
        bad = [rel for rel, i in man.get("files", {}).items() if not (d / rel).exists() or (d / rel).stat().st_size != i["bytes"] or sha(d / rel) != i["sha256"]]
        rec["hash_ok"], rec["hash_bad_n"], rec["manifest_sha256"] = not bad, len(bad), sha(mp)
    else:
        rec["manifest"] = None
    rows = [json.loads(l) for l in (d / "steps.jsonl").read_text().splitlines() if l.strip()]
    rec["steps"] = len(rows); rec["frames_files"] = len(list((d / "frames").glob("*.npz")))
    rec["phases"] = sorted({str(r.get("phase")) for r in rows})
    rec["action_rows_complete"] = sum(1 for r in rows if isinstance(r.get("action"), dict) and all(
        isinstance(r["action"].get(a), dict) and r["action"][a].get("q") is not None for a in ("left", "right")))
    ts = [sim_time(r) for r in rows]
    rec["sim_span_s"] = round(ts[-1] - ts[0], 3) if ts and None not in ts else None
    rec["wall_span_s"] = round(rows[-1]["t_wall"] - rows[0]["t_wall"], 2) if rows and "t_wall" in rows[0] else None
    ver = None
    if meta.get("schema") == "crossbot-episode/v1" and rows and rec["frames_files"] == len(rows):
        ep = load_episode(d)
        g = gate_episode(ep, validate_episode); rec["gate_errors"] = g["errors"]
        stale = first_frame_discontinuity(ep)
        rec["stale_start"] = bool(stale)
        if (rec.get("goal") or {}).get("type") == "press":
            ver = SK.verify_press(ep); rec["verifier"] = ver
    rec.update(SK.classify(rec, ver))
    return rec


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("roots", nargs="+"); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    try:
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)   # below normal on Windows
    except Exception:
        pass
    n = 0
    with open(a.out, "w") as f:
        for r in a.roots:
            for stp in sorted(Path(r).rglob("steps.jsonl")):
                if not (stp.parent / "meta.json").exists():
                    continue
                try:
                    rec = inspect(stp.parent)
                except Exception as e:
                    rec = {"path": str(stp.parent), "class": "unusable", "reasons": [f"inspect error {e!r}"[:300]]}
                f.write(json.dumps(rec, default=str) + "\n"); n += 1
    print(json.dumps({"episodes": n, "out": a.out}))


if __name__ == "__main__":
    main()
