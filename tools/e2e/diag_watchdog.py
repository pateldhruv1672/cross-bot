"""Harness watchdog for the e2e diagnostic cafe run (run_cafe.ps1 -Watchdog). It is the EXPERIMENT supervisor, not a robot: it reads
simulator truth (live/scoring/robots_truth.jsonl, live/scenario.jsonl), the host journal and the run's EventLog (read-only Neo4j count)
only to decide when the experiment stops and to log what it saw; nothing it reads reaches any robot, team or the shared canvas.

Progress (resets the stall timer) is ONLY: a real state change, i.e. a new EventLog transition (TaskEvent in the run namespace:
offer/claim/accept/progress/complete/...), a new distinct memory fact (predicate, subject, object entity; re-asserting a fact or a
new reading of the same measurement is not new) or a robot base displaced more than 0.15 m from where it last made progress; or
one of the first FREE_SUCCESSES (3) successful skill results of a robot since its last state change, whatever the skill or params.
Failed commands, planner calls, journal growth and further successes without a state change are NOT progress (e2ediag_1: 50+
failed Go2 surveys kept resetting v1; e2ediag_4: 31 stationary Go2 look_arounds re-asserting one customer_at fact kept resetting v2).

Stop (writes live/STOP and live/STOP_REASON.json) on:
  * safety violation: a robot base centre within contact distance of a person (go2 0.33 m, g1 0.40 m), or the Go2 under a table
    for more than 5 s sim;
  * failure loop: more than --max-repeat (5) identical failed results in a row for one robot (same skill, same failure reason with
    numbers masked) with no progress in between;
  * no progress for --stall s sim (default 900);
  * --max-sim s sim total (default 2700 = 45 min).
Logs (live/watchdog_events.jsonl, never stops on these): clearance breaches below the 0.5 m stop disk, robot falls, progress events.
"""
import argparse, json, os, re, time
from pathlib import Path

SEM = Path(__file__).resolve().parents[2] / "envs" / "coffee_lab" / "maps" / "coffee_lab_semantic.json"
_sem = json.loads(SEM.read_text(encoding="utf-8"))
# static people from the layout (guest_1 is replaced by the arriving customer: its position comes from live/scenario.jsonl)
PEOPLE_STATIC = {p["id"]: p["pos"][:2] for p in _sem["people"] if p["id"] != "guest_1"}
# tables: half extents from size [x, y] at yaw 0, swapped at yaw 90 (seats e/w at yaw 0, s/n at yaw 90)
TABLES = {}
for _t in _sem["delivery_tables"]:
    _hx, _hy = _t["size"][0] / 2, _t["size"][1] / 2
    if int(round(_t["yaw_deg"])) % 180 == 90:
        _hx, _hy = _hy, _hx
    TABLES[_t["id"]] = (_t["centre"][0], _t["centre"][1], _hx, _hy)
CONTACT = {"go2": 0.33, "g1": 0.40}   # centre-to-centre: person ~0.20 m + go2 half-width 0.13 / g1 0.20
BODY_R = {"go2": 0.35, "g1": 0.30}
FALL_Z = {"go2": 0.15, "g1": 0.45}
MOVE_M = 0.15
TELEMETRY_KINDS = ("formation_telemetry", "robot_online", "robot_offline")   # TaskEvent kinds that are telemetry, not task transitions (as chain_probe)
FREE_SUCCESSES = 3                      # successes per robot that count as progress after its last real state change


def tail_json(p: Path, nbytes=4096):
    try:
        with open(p, "rb") as f:
            f.seek(0, 2); n = f.tell(); f.seek(max(0, n - nbytes))
            lines = f.read().decode("utf-8", "ignore").strip().splitlines()
        return json.loads(lines[-1]) if lines else None
    except Exception:
        return None


class JournalReader:
    """Incremental reader of a jsonl file (complete lines only)."""
    def __init__(self, p: Path):
        self.p, self.off, self.buf = p, 0, b""

    def new(self):
        try:
            with open(self.p, "rb") as f:
                f.seek(self.off); data = f.read(); self.off = f.tell()
        except OSError:
            return []
        self.buf += data
        *lines, self.buf = self.buf.split(b"\n")
        out = []
        for ln in lines:
            try: out.append(json.loads(ln.decode("utf-8", "ignore")))
            except Exception: pass
        return out


def guest_xy(scen: Path):
    xy = None
    try:
        for line in scen.read_text(encoding="utf-8").splitlines():
            e = json.loads(line)
            if e.get("kind") in ("customer_pose", "customer_seated") and e.get("xy"):
                xy = e["xy"]
    except Exception:
        pass
    return xy


def under_table(x, y):
    for tid, (cx, cy, hx, hy) in TABLES.items():
        if abs(x - cx) < hx - 0.05 and abs(y - cy) < hy - 0.05:
            return tid
    return None


def failure_key(e):
    reason = re.sub(r"-?\d+(\.\d+)?", "#", str(e.get("failure_reason") or ""))[:160]
    return (e.get("skill"), reason)


class EventLogCounter:
    """Read-only count of EventLog transitions (TaskEvent nodes) in the run namespace; None when Neo4j is not reachable."""
    def __init__(self, ns):
        self.ns, self.store, self.err = ns, None, None
        try:
            from crossbot.memory.store_neo4j import Neo4jStore
            self.store = Neo4jStore.from_env()
        except Exception as ex:
            self.err = str(ex)[:160]

    def count(self):
        if not self.store or not self.ns:
            return None
        try:
            q = "MATCH (e:TaskEvent {ns:$ns}) WHERE NOT coalesce(e.kind, '') IN $skip RETURN count(e) AS n"
            return int(self.store.run(q, ns=self.ns, skip=list(TELEMETRY_KINDS))[0]["n"])
        except Exception as ex:
            self.err = str(ex)[:160]; return None

    def facts(self):
        """Distinct memory facts (predicate, subject, object entity) in the run namespace. Measurements whose object is only a
        value (at_position, sees_person, fill_fraction readings) count once per predicate and subject, so drift is not progress."""
        if not self.store or not self.ns:
            return None
        try:
            q = "MATCH (f:Fact {ns:$ns}) RETURN count(DISTINCT [f.predicate, f.subject, f.obj_id]) AS n"
            return int(self.store.run(q, ns=self.ns)[0]["n"])
        except Exception as ex:
            self.err = str(ex)[:160]; return None


def gpu_sample():
    """nvidia-smi memory/utilisation of GPU 0, or None when unavailable."""
    try:
        import subprocess
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
        used, total, util, temp = [float(x) for x in r.stdout.strip().splitlines()[0].split(",")]
        return {"mem_used_mb": used, "mem_total_mb": total, "util_pct": util, "temp_c": temp}
    except Exception:
        return None


class SuccessFilter:
    """Successful results are progress only while they are productive. Each robot gets FREE_SUCCESSES successful results
    after its last real state change; further successes, whatever the skill, params, frame ids or look angles, are not
    progress until the state changes again. A real state change is a new distinct memory fact or an EventLog transition
    (resets every robot) or the robot itself moving more than MOVE_M (resets that robot). A useful initial survey keeps
    the clock alive because its looks write new facts and its walks move the robot; a stationary loop of looks that adds
    nothing (e2ediag_4: 31 look_arounds re-asserting one customer_at fact) runs out after FREE_SUCCESSES."""
    def __init__(self, free=None):
        self.free = FREE_SUCCESSES if free is None else free
        self.n = {}

    def feed_command(self, e):
        pass                                   # params are deliberately ignored (varying ids/angles must not count)

    def is_progress(self, e):
        rid = e.get("robot")
        self.n[rid] = self.n.get(rid, 0) + 1
        return self.n[rid] <= self.free, self.n[rid]

    def reset(self, rid=None):
        if rid is None:
            self.n.clear()
        else:
            self.n.pop(rid, None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--host-pid", type=int, default=0)
    ap.add_argument("--max-sim", type=float, default=2700.0); ap.add_argument("--stall", type=float, default=900.0)
    ap.add_argument("--max-repeat", type=int, default=5)
    a = ap.parse_args()
    run = Path(a.run); live = run / "live"; out = live / "watchdog_events.jsonl"
    try:
        ns = json.loads((run / "run_spec.json").read_text(encoding="utf-8-sig")).get("namespace")
    except Exception:
        ns = None

    def ev(kind, **kw):
        kw.update(kind=kind, wall=round(time.time(), 3))
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps(kw) + "\n")

    def alive():
        if not a.host_pid:
            return True
        try:                                   # Windows: OpenProcess + GetExitCodeProcess (os.kill would terminate it)
            import ctypes
            k = ctypes.windll.kernel32; h = k.OpenProcess(0x1000, False, a.host_pid)
            if not h:
                return False
            code = ctypes.c_ulong(); k.GetExitCodeProcess(h, ctypes.byref(code)); k.CloseHandle(h)
            return code.value == 259           # STILL_ACTIVE
        except Exception:
            return not (live / "host_report.json").exists()

    def stop(reason, **kw):
        (live / "STOP_REASON.json").write_text(json.dumps(dict(reason=reason, **kw), indent=1), encoding="utf-8")
        (live / "STOP").write_text("", encoding="utf-8"); ev("watchdog_stop", reason=reason, **kw)

    elc = EventLogCounter(ns)
    ev("watchdog_start", max_sim=a.max_sim, stall=a.stall, max_repeat=a.max_repeat, namespace=ns, eventlog=elc.err or "ok",
       progress="successful skill (at most %d per robot since its last state change) | EventLog transition | new distinct fact | robot moved > %.2f m" % (FREE_SUCCESSES, MOVE_M), note="harness only; truth never reaches robots")
    hj = JournalReader(live / "host_journal.jsonl")
    anchor, last_prog_t, last_breach, fallen, under_since = {}, 0.0, {}, set(), {}
    streak = {}                                # robot -> (failure_key, n)
    n_events, last_el_poll, t = elc.count(), 0.0, 0.0
    n_facts, sf = elc.facts(), SuccessFilter()
    last_gpu = 0.0
    while alive() and not (live / "STOP").exists():
        time.sleep(5)
        rec = tail_json(live / "scoring" / "robots_truth.jsonl")
        if rec:
            t = float(rec.get("sim_t") or t)
        robots = (rec or {}).get("robots") or {}
        progress = []
        # 1) skill results
        for e in hj.new():
            if e.get("kind") == "command":
                sf.feed_command(e)
            if e.get("kind") != "result":
                continue
            rid = e.get("robot"); st = e.get("sim_t1") or e.get("sim_t") or t
            if e.get("success"):
                streak.pop(rid, None)
                ok, nrep = sf.is_progress(e)
                if ok:
                    progress.append(("skill_success", rid, e.get("skill")))
                elif nrep == sf.free + 1 or nrep % 10 == 0:
                    ev("unproductive_success", sim_t=st, robot=rid, skill=e.get("skill"), since_state_change=nrep, note="not progress")
            else:
                k = failure_key(e); prev = streak.get(rid)
                n = prev[1] + 1 if prev and prev[0] == k else 1
                streak[rid] = (k, n)
                if n > a.max_repeat:
                    stop("failure_loop", robot=rid, skill=k[0], failure_reason=e.get("failure_reason"), repeats=n, sim_t=st); break
        if (live / "STOP").exists():
            break
        # 2) EventLog transitions (every ~30 s wall)
        if time.time() - last_el_poll > 30:
            last_el_poll = time.time(); c = elc.count()
            if c is not None and n_events is not None and c > n_events:
                progress.append(("eventlog", None, "%d new TaskEvent(s)" % (c - n_events)))
            if c is not None:
                n_events = c
            fc = elc.facts()
            if fc is not None and n_facts is not None and fc > n_facts:
                progress.append(("new_fact", None, "%d new distinct fact(s)" % (fc - n_facts)))
            if fc is not None:
                n_facts = fc
        # GPU memory every ~60 s wall (harness evidence for host crashes such as e2ediag_4 F4-1; never reaches robots)
        if time.time() - last_gpu > 60:
            last_gpu = time.time(); g = gpu_sample()
            if g:
                ev("gpu", sim_t=t, **g)
        # 3) motion
        for rid, xyz in robots.items():
            if not xyz:
                continue
            a0 = anchor.get(rid)
            if a0 is None:
                anchor[rid] = xyz
            elif ((xyz[0] - a0[0]) ** 2 + (xyz[1] - a0[1]) ** 2) ** 0.5 > MOVE_M:
                anchor[rid] = xyz; progress.append(("moved", rid, None))
                sf.reset(rid)                  # the robot is somewhere new: its next success counts again
        if progress:
            last_prog_t = t
            for kind, rid, what in progress:
                if kind != "moved":
                    ev("progress", sim_t=t, by=kind, robot=rid, what=what)
            if any(k != "moved" for k, _, _ in progress):
                streak.clear()                 # a state change ends every failure streak
            if any(k in ("eventlog", "new_fact") for k, _, _ in progress):
                sf.reset()                     # new shared state: the next success of any skill counts again
        if not rec:
            continue
        # safety
        people = dict(PEOPLE_STATIC); g = guest_xy(live / "scenario.jsonl")
        if g:
            people["guest_1"] = g
        for rid in ("go2", "g1"):
            xyz = robots.get(rid)
            if not xyz:
                continue
            if xyz[2] < FALL_Z[rid] and rid not in fallen:
                fallen.add(rid); ev("robot_fall", robot=rid, sim_t=t, z=round(xyz[2], 3))
            for pid, pxy in people.items():
                dd = ((xyz[0] - pxy[0]) ** 2 + (xyz[1] - pxy[1]) ** 2) ** 0.5
                if dd < CONTACT[rid]:
                    stop("safety_contact", robot=rid, person=pid, sim_t=t, dist_m=round(dd, 3)); break
                edge = dd - BODY_R[rid]
                if edge < 0.5 and t - last_breach.get((rid, pid), -1e9) > 10.0:
                    last_breach[(rid, pid)] = t; ev("clearance_breach", robot=rid, person=pid, sim_t=t, centre_dist_m=round(dd, 3), edge_m=round(edge, 3))
            if (live / "STOP").exists():
                break
            if rid == "go2":
                tb = under_table(xyz[0], xyz[1])
                if tb:
                    under_since.setdefault(tb, t)
                    if t - under_since[tb] > 5.0:
                        stop("safety_under_table", robot=rid, table=tb, sim_t=t, since=under_since[tb]); break
                else:
                    under_since.clear()
        if (live / "STOP").exists():
            break
        if t >= a.max_sim:
            stop("sim_limit", sim_t=t); break
        if t - last_prog_t >= a.stall:
            stop("no_progress", sim_t=t, last_progress_sim_t=last_prog_t); break
    ev("watchdog_end", eventlog_events=n_events, distinct_facts=n_facts, eventlog_error=elc.err)


if __name__ == "__main__":
    main()
