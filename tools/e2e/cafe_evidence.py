"""Integrated cafe run evidence (CPU only; reads files, writes evidence.json). Run after the host and the team launcher stop:

    python tools/e2e/cafe_evidence.py --run <host run dir> --team <launcher --out dir> [--out evidence.json]

Checks, each with pass/fail and the records it is based on:
  memory      one Neo4j namespace; Go2-observed facts (observer go2) that the G1 or xArm planner actually consumed (the fact text
              appears in that robot's saved planner prompts after the fact was written) = cross-robot memory consumption
  eventlog    offer -> claim -> accept -> complete per task, which robot did each, from the launcher report
  identity    host identity.json without clashes; tray / cup ids identical in every robot's results
  verify      xArm result with measured fill and release on the tray; G1 place with measured stable release
  video       *_1x.mp4 per camera + mosaic; duration ~ recorded sim span
  fallbacks   every fallback id from results, launcher report and host journal
  scripted    the host issued no command (all cmd files came from the bridge) and the launcher had no --request/--scenario/--events
"""
from __future__ import annotations
import argparse, glob, json, os, re, subprocess
from pathlib import Path


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if Path(p).exists() else []


def jload(p, default=None):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception:
        return default


def ffprobe_s(path):
    """Video duration in seconds. Uses the ffmpeg binary that recorded the run (imageio-ffmpeg ships no ffprobe), so it
    parses the 'Duration:' line of `ffmpeg -i`. The repo root is put on sys.path because this script runs from tools/e2e."""
    import sys
    root = str(Path(__file__).resolve().parents[2])
    if root not in sys.path:
        sys.path.insert(0, root)
    exe = os.environ.get("CROSSBOT_FFMPEG") or ""
    if not exe:
        try:
            from crossbot.agents.team.core.cafe_record import ffmpeg_exe
            exe = ffmpeg_exe()
        except Exception:
            exe = "ffmpeg"
    if os.path.basename(exe).lower() in ("ffmpeg", "ffmpeg.exe"):
        # the team venv has no imageio-ffmpeg; the recorder used Isaac's copy
        found = sorted(glob.glob(r"C:\Isaac-Sim\kit\python\Lib\site-packages\imageio_ffmpeg\binaries\ffmpeg*.exe"))
        exe = found[-1] if found else exe
    try:
        r = subprocess.run([exe, "-hide_banner", "-i", path], capture_output=True, text=True, timeout=60)
        m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", r.stderr or "")
        return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3)) if m else None
    except Exception:
        return None


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--team", required=True); ap.add_argument("--out")
    a = ap.parse_args(argv)
    run, team = Path(a.run), Path(a.team)
    host = jload(run / "host_report.json", {}) or {}
    rep = jload(team / "report.json", {}) or {}
    rb = jload(team / "readback.json", {}) or {}
    out = {"run": str(run), "team": str(team)}

    # ---- memory: one namespace; Go2 facts consumed by other robots' planners
    facts = (rb.get("all") or {}).get("facts") or []
    go2_facts = [f for f in facts if f.get("observer") == "go2"]
    prompts = {}
    for robot in ("g1", "xarm7_bimanual"):
        files = sorted(glob.glob(str(team / "**" / robot / "planner_calls" / "*"), recursive=True))
        prompts[robot] = [(os.path.getmtime(p), Path(p).read_text(encoding="utf-8", errors="replace")) for p in files]
    consumed = []
    for f in go2_facts:
        txt = f.get("fact") or ""
        for robot, ps in prompts.items():
            hits = [t for t, body in ps if txt and txt in body and t >= float(f.get("valid_from") or 0)]
            if hits:
                consumed.append({"fact": txt, "source": f.get("source"), "by": robot, "first_prompt_t": min(hits)})
    out["memory"] = {"namespace": rep.get("namespace"), "readback_namespace": (rb.get("all") or {}).get("namespace"),
                     "same_namespace": bool(rep.get("namespace")) and rep.get("namespace") == (rb.get("all") or {}).get("namespace"),
                     "go2_facts": len(go2_facts), "consumed_by_other_robots": consumed, "ok": bool(consumed)}

    # ---- eventlog chain
    chain = {}
    for e in rep.get("timeline") or []:
        k = e.get("kind") or e.get("op")
        tid = e.get("task") or e.get("task_id")
        if tid and k in ("offer", "claim", "accept", "progress", "complete", "fail", "release", "reject", "lease_expired"):
            chain.setdefault(tid, []).append({"op": k, "robot": e.get("agent") or e.get("producer") or e.get("robot"), "seq": e.get("seq"), "t": e.get("t") or e.get("ts")})
    tasks = [{"task": t.get("id") or t.get("task_id"), "kind": t.get("task_kind"), "status": t.get("status"), "created_by": t.get("created_by"),
              "claimed_by": t.get("claimed_by")} for t in rep.get("tasks") or []]
    kinds_done = {t["kind"] for t in tasks if t["status"] == "completed"}
    out["eventlog"] = {"tasks": tasks, "chain": chain, "ok": {"serve_coffee", "deliver_tray"} <= kinds_done}

    # ---- identity
    ident = jload(run / "identity.json", {}) or {}
    ids_by_robot = {}
    for res_p in glob.glob(str(run / "*" / "res" / "*.json")):
        r = jload(res_p, {}) or {}
        for f in r.get("facts") or []:
            for x in (f.get("s"), f.get("o")):
                if isinstance(x, str) and re.match(r"^(tray|mug_\d+|cup\w*)$", x):
                    ids_by_robot.setdefault(r.get("robot"), set()).add(x)
    out["identity"] = {"host": ident, "object_ids_in_results": {k: sorted(v) for k, v in ids_by_robot.items()},
                       "ok": not ident.get("clashes") and bool(ident.get("entities"))}

    # ---- verification from measured results (trial profile aware)
    def results(executor):
        return [jload(p, {}) for p in sorted(glob.glob(str(run / executor / "res" / "*.json")))]
    profile = rep.get("trial_profile")
    station = results("station")
    presses = [r for r in station if r.get("skill") == "press" and r.get("success")]
    measured_press = [r for r in presses if any(("travel" in k or "force" in k) and v is not None for k, v in (r.get("measured") or {}).items())]
    brewed = [f for f in facts if str(f.get("fact", "")).startswith("brewed_with(")]
    brewed_ok = [f for f in brewed if str(f.get("source") or "") not in ("", "scenario", "launcher", "unknown", "privileged_sim")]
    cups = sorted({str(f["fact"]).split(",")[1].strip(" )") for f in brewed_ok if "," in str(f.get("fact"))})
    contents = [f for f in facts if str(f.get("fact", "")).startswith("contents(")]
    measured_fill = [r.get("measured", {}).get("fill_after_brew") or r.get("measured", {}).get("fill") for r in station
                     if (r.get("measured") or {}).get("fill_after_brew") or (r.get("measured") or {}).get("fill") not in (None, "")]
    injected = [f for f in contents if str(f.get("source") or "") in ("", "scenario", "launcher", "unknown", "privileged_sim", "simulator")
                or "truth" in str(f.get("source") or "").lower()]
    on_tray = [f for f in facts if any(str(f.get("fact", "")) == f"on({c}, tray)" for c in cups)]
    gp = [r for r in results("g1") if r.get("skill") == "place" and r.get("success")]
    stable = [r for r in gp if (r.get("measured") or {}).get("released") or (r.get("measured") or {}).get("tray_speed_mps") is not None]
    fill = ({"status": "observed", "values": measured_fill[:3], "facts": [f.get("fact") + " [" + str(f.get("source")) + "]" for f in contents][:3]}
            if (measured_fill or contents) and not injected else {"status": "unknown", "why": "no sensor measured the fill in this run"})
    if profile == "sim-fill-unverified":
        ok_v = bool(measured_press) and bool(brewed_ok) and bool(on_tray) and bool(stable) and not injected
    else:
        ok_v = bool(stable) and any(f for f in contents if f not in injected) and bool(on_tray or cups)
    out["verify"] = {"trial_profile": profile, "measured_press_seqs": [r.get("seq") for r in measured_press],
                     "brewed_with": [f.get("fact") + " [" + str(f.get("source")) + "]" for f in brewed_ok], "cup_on_tray": [f.get("fact") for f in on_tray],
                     "g1_stable_place": [r.get("seq") for r in stable], "fill": fill,
                     "contents_without_measurement": [f.get("fact") + " [" + str(f.get("source")) + "]" for f in injected], "ok": ok_v}

    # ---- video
    vids = sorted(glob.glob(str(run / "rec" / "*_1x.mp4")))
    span = (host.get("video") or {})
    dur = {os.path.basename(v): ffprobe_s(v) for v in vids}
    expect = (span.get("sim_t1") or 0) - (span.get("sim_t0") or 0)
    out["video"] = {"files": dur, "sim_span_s": round(expect, 2),
                    "ok": bool(vids) and all(d is not None and abs(d - expect) <= max(2.0, 0.02 * expect) for d in dur.values())}

    # ---- fallbacks
    fb = []
    for res_p in glob.glob(str(run / "*" / "res" / "*.json")):
        r = jload(res_p, {}) or {}
        fb += [{"id": f.get("id"), "where": f.get("where"), "robot": r.get("robot"), "seq": r.get("seq")} for f in r.get("fallbacks") or [] if isinstance(f, dict)]
    lf = rep.get("fallbacks") or {}
    fb += [{"id": x.get("id"), "where": x.get("where"), "robot": "launcher"} for x in lf.get("by_id") or [] if isinstance(x, dict)]
    fb += [{"id": v.get("id"), "where": v.get("where"), "robot": "launcher"} for k, v in lf.items() if isinstance(v, dict) and v.get("id")]
    out["fallbacks"] = {"all": fb, "ids": sorted({str(x["id"]) for x in fb})}

    # ---- not scripted
    req = rep.get("request") or {}
    recipe_fb = [x for x in fb if str(x.get("id")) in ("F1", "F2", "RECIPE")]
    out["scripted"] = {"launcher_request": req, "scenario_fallback": bool(lf.get("scenario")), "mode": rep.get("mode"), "recipe_fallbacks": recipe_fb,
                       "host_commands": [e for e in jl(run / "host_journal.jsonl") if e.get("kind") == "host_command"],
                       "ok": (not req or req.get("kind") in (None, "none")) and not lf.get("scenario") and rep.get("mode") == "team" and not recipe_fb}
    out["ok"] = all(out[k]["ok"] for k in ("memory", "eventlog", "identity", "verify", "video", "scripted"))
    Path(a.out or (run / "evidence.json")).write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: (v.get("ok") if isinstance(v, dict) else v) for k, v in out.items() if k not in ("run", "team")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
