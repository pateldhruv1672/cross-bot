"""Summarise recorded crossbot-episode/v1 episodes: validator result, phases, button travel (target and neighbours),
object track, per-stage outcome. Reads only the recorded files (steps.jsonl, meta.json, manifest.json), so numbers in
evidence docs come from the recording, not from the collector's own log.

    python tools/datagen/episode_report.py runs/coffee_flow/press_v1/press_button__one_cup__0000__a0 [...] --out report.json
"""
import argparse, json, math, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from crossbot.hal.episode import validate_episode


def tilt_deg(q):
    w, x, y, z = q; return math.degrees(math.acos(max(-1.0, min(1.0, 1 - 2 * (x * x + y * y)))))


def report(d: Path):
    meta = json.loads((d / "meta.json").read_text()); rows = [json.loads(l) for l in (d / "steps.jsonl").read_text().splitlines() if l.strip()]
    man = json.loads((d / "manifest.json").read_text()) if (d / "manifest.json").exists() else {}
    v = validate_episode(str(d), check_hashes=True, max_frames=10 ** 6)
    phases = []
    for i, r in enumerate(rows):
        ph = r.get("phase") or (r.get("extra") or {}).get("phase")
        if not phases or phases[-1]["phase"] != ph:
            phases.append({"phase": ph, "first_step": i, "t_sim": r.get("t_sim", (r.get("extra") or {}).get("t_sim"))})
    def ex(r, k):
        return r.get(k, (r.get("extra") or {}).get(k))
    btn = {}
    for r in rows:
        for b, x in (ex(r, "buttons") or {}).items():
            e = btn.setdefault(b, {"max_mm": -1e9, "min_mm": 1e9})
            e["max_mm"] = max(e["max_mm"], x * 1000); e["min_mm"] = min(e["min_mm"], x * 1000)
    for b, e in btn.items():
        e["final_mm"] = round((ex(rows[-1], "buttons") or {}).get(b, 0.0) * 1000, 3); e["max_mm"] = round(e["max_mm"], 3); e["min_mm"] = round(e["min_mm"], 3)
    obj = [ex(r, "object_pose") for r in rows if ex(r, "object_pose")]
    out = {"episode": d.name, "schema": meta.get("schema"), "task": meta.get("task"), "variant": meta.get("variant"), "index": meta.get("index"),
           "attempt": meta.get("attempt"), "steps": len(rows), "frames_on_disk": len(list((d / "frames").glob("*.npz"))),
           "bytes": man.get("total_bytes"), "outcome": man.get("outcome"), "success": man.get("success"), "failure_mode": man.get("failure_mode"),
           "validate_episode": v, "phases": phases, "buttons": btn,
           "target_source": meta.get("target_source"), "expert_type": meta.get("expert_type"), "station": meta.get("station")}
    if obj:
        out["object"] = {"start_pos": [round(c, 4) for c in obj[0]["pos"]], "end_pos": [round(c, 4) for c in obj[-1]["pos"]],
                         "max_tilt_deg": round(max(tilt_deg(o["quat"]) for o in obj), 2), "end_tilt_deg": round(tilt_deg(obj[-1]["quat"]), 2)}
    try:
        notes = json.loads(man.get("notes") or "{}"); out["collector_result"] = notes
    except Exception:
        out["collector_notes_raw"] = (man.get("notes") or "")[:2000]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("episodes", nargs="+"); ap.add_argument("--out", default="")
    a = ap.parse_args()
    reps = [report(Path(p)) for p in a.episodes]
    s = json.dumps(reps, indent=1, default=str)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(s + "\n")
    print(s)
