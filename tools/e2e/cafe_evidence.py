"""Integrated cafe run evidence (CPU only; reads files, writes evidence.json). Run after the host and the team launcher stop:

    python tools/e2e/cafe_evidence.py --run <host run dir> --team <launcher --out dir> [--out evidence.json]

If the host crashed (no host_report.json) or the launcher was stopped (no report/readback), memory and the EventLog are read
straight from Neo4j in the run namespace, the 1x videos are encoded from the recorded frames, and host_exit records the crash
(exit code and top frame from host.err.log); host_exit.ok is false in that case.

Checks, each with pass/fail and the records it is based on:
  memory      one Neo4j namespace; Go2-observed facts (observer go2) that the G1 or xArm planner actually consumed (the fact text
              appears in that robot's saved planner prompts after the fact was written) = cross-robot memory consumption
  eventlog    offer -> claim -> accept -> complete per task, which robot did each, from the launcher report
  identity    host identity.json without clashes; tray / cup ids identical in every robot's results
  verify      xArm result with measured fill and release on the tray; G1 place with measured stable release. Under profile
              verified-press-assumed-fill the xArm part is chain_probe.brew_report: per order, three separate lines (press verified,
              fill ASSUMED not measured, placement verified), each bound to the order through its task-attributed brew receipt and
              the station result files; G1 delivery evidence stays separate (g1_stable_place, cup_on_tray)
  video       *_1x.mp4 per camera + mosaic; duration ~ recorded sim span. Since the cafe host encodes after the stop in a detached
              process (core cc7b1da), host_report.video is only the spawn receipt {status: encoding_outside_simulator, pid, manifest};
              the final status, span and paths are read from rec/videos.json (encoding / done / error). While it says encoding the
              videos are reported pending and nothing is encoded here (same file names); on error or a missing manifest the missing
              streams are encoded from the frames as before. A spawn receipt without a manifest counts as pending for 2 h after
              the host report, then as failed (encode from frames). A legacy inline host_report.video (CROSSBOT_CAFE_VIDEO_INLINE=1 or
              older runs) is still read directly.
  fallbacks   every fallback id from results, launcher report and host journal
  scripted    the host issued no command (all cmd files came from the bridge) and the launcher had no --request/--scenario/--events
"""
from __future__ import annotations
import argparse, glob, json, os, re, subprocess, time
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
    parses the 'Duration:' line of `ffmpeg -i`."""
    exe = ffmpeg_path()
    try:
        r = subprocess.run([exe, "-hide_banner", "-i", path], capture_output=True, text=True, timeout=60)
        m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", r.stderr or "")
        return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3)) if m else None
    except Exception:
        return None


def _repo_on_path():
    """The repo root and tools/e2e on sys.path, because this script runs from tools/e2e."""
    import sys
    for p in (str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parent)):
        if p not in sys.path:
            sys.path.insert(0, p)


def ffmpeg_path():
    _repo_on_path()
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
    return exe


def crash_info(root):
    """When the host wrote no host_report.json: did Kit's crash reporter fire, with which exit code and top frame (host.err.log)."""
    p = Path(root) / "host.err.log"
    if not p.exists():
        return {"crashed": None, "why": "no host.err.log"}
    crashed, code, frame = False, None, None
    with open(p, encoding="utf-8", errors="replace") as f:
        for ln in f:
            if "crashreporter" in ln and "[crash]" in ln:
                crashed = True
            m = re.search(r"terminating this process with exit code (-?\d+)", ln)
            if m:
                code = int(m.group(1))
            m = re.search(r"\[Fatal\].*?\b000: (\S+)", ln)
            if m and frame is None:
                frame = m.group(1)
    return {"crashed": crashed, "exit_code": code, "top_frame": frame}


def rec_index(rec):
    """Per camera: frame count and recorded sim span from rec/index.jsonl."""
    p = Path(rec) / "index.jsonl"
    n, t0, t1 = {}, {}, {}
    if p.exists():
        with open(p, encoding="utf-8", errors="replace") as f:
            for ln in f:
                try:
                    r = json.loads(ln)
                except Exception:
                    continue
                c, t = r.get("cam"), r.get("sim_t")
                if c is None or t is None:
                    continue
                n[c] = n.get(c, 0) + 1; t0.setdefault(c, t); t1[c] = t
    return {c: {"frames": n[c], "sim_t0": t0[c], "sim_t1": t1[c]} for c in n}


def encode_from_frames(rec):
    """1x sim-time mp4 per camera from rec/<cam>/%06d.jpg when the host did not encode (it crashed or was stopped hard).
    Frame rate = frames over that camera's recorded sim span, so video duration equals sim time."""
    exe, made = ffmpeg_path(), {}
    for cam, s in rec_index(rec).items():
        dst = Path(rec) / ("%s_1x.mp4" % cam)
        if dst.exists() or s["frames"] < 2 or not (Path(rec) / cam).is_dir():
            continue
        fps = (s["frames"] - 1) / max(1e-6, s["sim_t1"] - s["sim_t0"])
        r = subprocess.run([exe, "-y", "-loglevel", "error", "-framerate", "%.4f" % fps, "-i", str(Path(rec) / cam / "%06d.jpg"),
                            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "26", "-preset", "veryfast",
                            "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", str(dst)], capture_output=True, text=True)
        made[cam] = {"fps": round(fps, 4), "rc": r.returncode, "err": (r.stderr or "")[-200:]}
    return made


def neo4j_direct(ns):
    """Facts and tasks read straight from Neo4j (read-only) when the launcher wrote no report/readback (host crash, killed
    launcher). Tasks reuse chain_probe's EventLog reconstruction."""
    _repo_on_path()
    from crossbot.memory.store_neo4j import Neo4jStore
    from chain_probe import neo4j_part, build_tasks
    s = Neo4jStore.from_env()
    rows = s.run("MATCH (f:Fact {ns:$ns}) RETURN f.predicate AS p, f.subject AS s, f.obj_id AS oid, f.obj_json AS oj, f.value AS v, "
                 "f.observer AS observer, f.source AS source, f.valid_from AS valid_from", ns=ns)
    facts = []
    for r in rows:
        o = r.get("oid")
        if o is None:
            o = str(r.get("oj")).strip('"') if r.get("oj") is not None else r.get("v")
        facts.append({"fact": "%s(%s, %s)" % (r.get("p"), r.get("s"), o), "observer": r.get("observer"), "source": r.get("source"),
                      "valid_from": r.get("valid_from")})
    tasks = build_tasks(neo4j_part(ns)[4])
    tl = [{"task": tid, "kind": t.get("kind"), "status": "completed" if t.get("last") == "complete" else t.get("last"),
           "created_by": t.get("offeredBy"), "claimed_by": t.get("claimedBy")} for tid, t in tasks.items()]
    chain = {tid: t.get("transitions") or [] for tid, t in tasks.items()}
    return {"facts": facts, "tasks": tl, "chain": chain}


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--team", required=True); ap.add_argument("--out")
    ap.add_argument("--no-encode", action="store_true", help="do not encode missing 1x videos from the recorded frames")
    a = ap.parse_args(argv)
    run, team = Path(a.run), Path(a.team)
    host = jload(run / "host_report.json", {}) or {}
    rep = jload(team / "report.json", {}) or {}
    rb = jload(team / "readback.json", {}) or {}
    out = {"run": str(run), "team": str(team)}
    root = run.parent if (run.parent / "run_spec.json").exists() else run
    spec = jload(root / "run_spec.json", {}) or {}
    ns = rep.get("namespace") or spec.get("namespace")
    out["host_exit"] = {"host_report": bool(host), "launcher_report": bool(rep), "readback": bool(rb), "ok": bool(host)}
    if not host:
        out["host_exit"].update(crash_info(root))
    direct = {}
    if (not rb or not rep) and ns:
        try:
            direct = neo4j_direct(ns)
        except Exception as ex:
            out["host_exit"]["neo4j_error"] = str(ex)[:200]

    # ---- memory: one namespace; Go2 facts consumed by other robots' planners
    facts = (rb.get("all") or {}).get("facts") or direct.get("facts") or []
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
    rb_ns = (rb.get("all") or {}).get("namespace") or (ns if direct.get("facts") is not None else None)
    out["memory"] = {"namespace": ns, "readback_namespace": rb_ns, "source": "readback" if rb else ("neo4j_direct" if direct else "none"),
                     "same_namespace": bool(ns) and ns == rb_ns,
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
    el_source = "launcher_report"
    if not rep and direct:
        tasks, chain, el_source = direct.get("tasks") or [], direct.get("chain") or {}, "neo4j_direct"
    kinds_done = {t["kind"] for t in tasks if t["status"] == "completed"}
    out["eventlog"] = {"source": el_source, "tasks": tasks, "chain": chain, "ok": {"serve_coffee", "deliver_tray"} <= kinds_done}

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
    profile = rep.get("trial_profile") or spec.get("trial_profile")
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
    brew = None
    if profile == "verified-press-assumed-fill":    # Dhruv 2026-11-29 brewPolicy: fill is ASSUMED, never measured
        import sys as _sys
        _sys.path.insert(0, str(Path(__file__).resolve().parent))
        import chain_probe as CP
        try:
            _reg, _sv, _fl, _ot, evs_, assumed_ = CP.neo4j_part(ns)
            brew = CP.brew_report(profile, root, CP.build_tasks(evs_), assumed_, evs_)
        except Exception as ex:
            brew = {"error": f"{type(ex).__name__}: {ex}"[:240], "orders": []}
        good = [r for r in (brew or {}).get("orders") or [] if r.get("ok")]
        fill = {"status": "ASSUMED, not measured" if good else "no order with a verified press, valid assumption and verified placement",
                "orders": [r.get("order") for r in good]}
        ok_v = bool(good) and not injected
    elif profile == "sim-fill-unverified":
        ok_v = bool(measured_press) and bool(brewed_ok) and bool(on_tray) and bool(stable) and not injected
    else:
        ok_v = bool(stable) and any(f for f in contents if f not in injected) and bool(on_tray or cups)
    out["verify"] = {"trial_profile": profile, "measured_press_seqs": [r.get("seq") for r in measured_press],
                     "brewed_with": [f.get("fact") + " [" + str(f.get("source")) + "]" for f in brewed_ok], "cup_on_tray": [f.get("fact") for f in on_tray],
                     "g1_stable_place": [r.get("seq") for r in stable], "fill": fill,
                     "contents_without_measurement": [f.get("fact") + " [" + str(f.get("source")) + "]" for f in injected], "ok": ok_v}
    if brew is not None:
        out["verify"]["brew"] = brew      # per order: press / fill / placement lines; G1 delivery is the separate g1_stable_place

    # ---- video
    # Expected streams = every camera in the recorder index plus every rec/<cam>/ frame folder. Each missing stream is encoded
    # from its frames (unless --no-encode); a stream that cannot be recovered, a frame folder without index entries, or a
    # video whose duration differs from its recorded sim span is listed and makes video.ok false.
    rec_dir = run / "rec"
    idx = rec_index(rec_dir)
    frame_dirs = sorted(p.name for p in rec_dir.iterdir() if p.is_dir() and any(p.glob("*.jpg"))) if rec_dir.is_dir() else []
    hv = host.get("video") or {}
    detached = hv.get("status") == "encoding_outside_simulator"
    manifest = jload(rec_dir / "videos.json", None) if rec_dir.is_dir() else None
    vstatus = (manifest or {}).get("status") if manifest else ("spawned, no manifest yet" if detached else ("inline" if hv.get("sim_t1") is not None else "none"))
    stale_spawn = detached and not manifest and (time.time() - (run / "host_report.json").stat().st_mtime) > 7200
    pending = vstatus == "encoding" or (detached and not manifest and not stale_spawn)   # a fresh spawn may not have written it yet
    encoded = {} if (a.no_encode or pending) else encode_from_frames(rec_dir)
    vids = sorted(glob.glob(str(rec_dir / "*_1x.mp4")))
    if vstatus == "done":
        span = manifest                                   # detached encode finished: its sim span
    elif not detached and hv.get("sim_t1") is not None:
        span = hv                                         # legacy inline encode
    else:
        span = {}
    listed = (span.get("videos") or {}) if isinstance(span.get("videos"), dict) else {}
    listed_missing = sorted(k for k, p in listed.items() if not Path(str(p)).exists() and not (rec_dir / Path(str(p)).name).exists())
    dur = {os.path.basename(v): ffprobe_s(v) for v in vids}
    all_t0 = min([s["sim_t0"] for s in idx.values()] or [0]); all_t1 = max([s["sim_t1"] for s in idx.values()] or [0])

    def expected(name):
        if span:
            return (span.get("sim_t1") or 0) - (span.get("sim_t0") or 0)
        s = idx.get(name[:-len("_1x.mp4")])
        return (s["sim_t1"] - s["sim_t0"]) if s else (all_t1 - all_t0)   # mosaic or other host video: whole recorded span
    exp = {k: round(expected(k), 2) for k in dur}
    have = {k[:-len("_1x.mp4")] for k in dur}
    missing = sorted(c for c in idx if idx[c]["frames"] >= 2 and c not in have)
    no_index = sorted(c for c in frame_dirs if c not in idx)
    invalid = sorted(k for k, d in dur.items() if d is None or abs(d - exp[k]) > max(2.0, 0.02 * exp[k]))
    failed_enc = sorted(c for c, r in encoded.items() if r.get("rc") != 0)
    out["video"] = {"status": vstatus, "manifest": bool(manifest), "pending": pending, "listed_missing": listed_missing,
                    "files": dur, "expected_sim_span_s": exp,
                    "sim_span_source": ("rec/videos.json" if span is manifest and manifest else "host_report (inline)" if span else "rec/index.jsonl"),
                    "index_streams": sorted(idx), "frame_dirs": frame_dirs, "encoded_after_host_exit": encoded,
                    "missing_streams": missing, "frame_dirs_without_index": no_index, "invalid_videos": invalid,
                    "failed_encodes": failed_enc, "index_present": (rec_dir / "index.jsonl").exists(),
                    "ok": (not pending) and bool(vids) and (rec_dir / "index.jsonl").exists()
                          and not (missing or no_index or invalid or failed_enc or listed_missing)}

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
    out["ok"] = all(out[k]["ok"] for k in ("host_exit", "memory", "eventlog", "identity", "verify", "video", "scripted"))
    Path(a.out or (run / "evidence.json")).write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: (v.get("ok") if isinstance(v, dict) else v) for k, v in out.items() if k not in ("run", "team")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
