#!/usr/bin/env python3
"""Sequential recorder for the G1 two-table tray transfer (simulation). One Isaac process per attempt, never two at once.
Stops at TARGET successful episodes, MAX attempts, or when <root>/STOP exists. Every attempt is kept and listed."""
import hashlib, json, pathlib, subprocess, sys, time
WORK = "/home/digital-twin-admin/Dhruv/wt/g1-table-pilot40"
root = pathlib.Path(sys.argv[1]); target = int(sys.argv[2]); max_attempts = int(sys.argv[3]); seed0 = int(sys.argv[4]); extra = sys.argv[5:]
(root / "attempts").mkdir(parents=True, exist_ok=True)
prog = root / "progress.jsonl"
rows = [json.loads(l) for l in prog.read_text().splitlines() if l.strip()] if prog.exists() else []
done = {r["seed"] for r in rows}
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
meta = {"task": ("g1_tray_transfer/slide_pick_carry_centre_place" if "--slide" in extra else "g1_tray_transfer/serving_table_to_dining_table"), "target_successes": target, "max_attempts": max_attempts, "seed0": seed0, "extra_args": extra,
        "git_head": subprocess.run(["git", "-C", WORK, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "uncommitted_sources_sha256": {f: sha(f"{WORK}/{f}") for f in ("crossbot/robots/g1/tray_two_tables_sim.py", "crossbot/robots/g1/two_tables.py", "run_two_tables.sh")},
        "started": time.strftime("%Y-%m-%d %H:%M:%S %Z")}
(root / "batch_meta.json").write_text(json.dumps(meta, indent=1))


def state(running=True):
    ok = [r for r in rows if r.get("success")]
    s = {"target": target, "successes": len(ok), "attempts": len(rows), "success_seeds": [r["seed"] for r in ok],
         "failed": [[r["seed"], r.get("failure")] for r in rows if not r.get("success")], "updated": time.time(), "running": running}
    (root / "progress.json").write_text(json.dumps(s, indent=1))
    return s


seed = seed0
state()
while sum(1 for r in rows if r.get("success")) < target and len(rows) < max_attempts and not (root / "STOP").exists():
    if seed in done:
        seed += 1; continue
    out = root / "attempts" / f"s{seed}"
    if out.exists():
        out.rename(root / "attempts" / f"s{seed}_stale_{int(time.time())}")
    t0 = time.time(); waits = 0
    while True:
        with open(root / "attempts" / f"s{seed}.log", "w") as lf:
            p = subprocess.run(["bash", WORK + "/run_two_tables.sh", str(seed), str(out), *extra], stdout=lf, stderr=subprocess.STDOUT)
        if p.returncode in (3, 4) and waits < 30 and not out.exists() and not (root / "STOP").exists():
            waits += 1; time.sleep(60); continue          # memory gate or another Isaac job: wait, this is not an attempt
        break
    row = {"seed": seed, "exit": p.returncode, "wall_s": round(time.time() - t0, 1), "waits": waits}
    try:
        d = json.load(open(out / "summary.json")); r = d["results"][0]; pl = r.get("place") or {}
        ep = d.get("episode") or {}
        man = json.load(open(pathlib.Path(ep["dir"]) / "manifest.json")) if ep.get("dir") else {}
        row.update(success=bool(r.get("success")) and not d.get("error") and bool(man.get("success")) and not man.get("writer_error") and (man.get("frames") or 0) > 50,
                   failure=r.get("failure"), error=(d.get("error") or "")[-300:] or None, phase=pl.get("final_phase") or r.get("phase_reached"),
                   blocked=pl.get("retreat_blocked") or pl.get("retreat_stopped") or pl.get("place_blocked"),
                   grasp_ok=(pl.get("grasp_check") or {}).get("ok"), grasp_reasons=(pl.get("grasp_check") or {}).get("reasons"),
                   tray_vs_dest_mm=pl.get("tray_vs_dest_mm"), cups=[pl.get("cups_upright"), pl.get("cups_on_tray"), len(d.get("payload_randomization") or [])],
                   spill=r.get("spill_ratio_max"), tilt_max_deg=r.get("tray_tilt_max_deg"), slip_mm=r.get("hand_slip_max_mm"),
                   resteps=len(d.get("restep_log") or []), world=(d.get("two_tables") or {}).get("world"), tray_yaw_deg=(d.get("two_tables") or {}).get("tray_yaw_deg"),
                   payload_kg=d.get("payload_kg"), payload=[[c["kind"], c["fill_fraction"]] for c in d.get("payload_randomization") or []],
                   sim_s=d.get("sim_s"), frames=man.get("frames"), episode_dir=ep.get("dir"), episode_mb=round((man.get("total_bytes") or 0) / 1e6, 1))
    except Exception as ex:  # noqa: BLE001
        row.update(success=False, failure=f"no usable summary: {ex!r}")
    rows.append(row); done.add(seed)
    with open(prog, "a") as f:
        f.write(json.dumps(row) + "\n")
    state(); seed += 1
s = state(running=False)
print("BATCH_DONE", json.dumps(s))
