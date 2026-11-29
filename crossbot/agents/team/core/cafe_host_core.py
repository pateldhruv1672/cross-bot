"""Shared cafe host core (pure Python, no Kit imports): the part of the ONE-process cafe host that is testable on a CPU.

The Kit shell (cafe_host.py) owns SimulationApp, the coffee_lab stage, PhysX and the cameras, and calls HostCore.tick() every
control tick. HostCore owns everything that must be identical for every robot:

  * executor slots: <run>/<executor>/{ready.json, cmd/, res/} exactly as the existing file protocol
    (Firebase parallelRun/e2eLive/protocol) that CoreLiveWorldServer (live.py) already speaks, so the team launcher does not change;
  * ONE command at a time per robot, all robots stepped in the same physics loop (controller.start / controller.step, LIVE_CAFE.md);
  * results written atomically with seq, sim_t0, sim_t1, wall_s and fallbacks [{id, where, why}]; a controller exception becomes
    a failed result with fallback HOST-EXC, never a silent retry;
  * physical identity: every controller declares entities() {pack id: prim path}; one pack id must name ONE prim for all robots
    (the same tray and cup), else the host refuses to start;
  * a host-side scenario controller (customer arrival) whose events go only to scenario.jsonl as scoring truth. The host never
    writes shared memory and never issues commands: commands come only from the robots' agents through the bridge.
"""
from __future__ import annotations
import importlib, json, os, shutil, time, traceback
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

REQUIRED_ROBOTS = ("xarm7_bimanual", "g1", "go2")
ACCEPTED_PROFILES = ("sim-fill-unverified", "verified-press-assumed-fill")
REQUIRED_PROFILE = "sim-fill-unverified"                         # fullCafeTrial/launchReadyContract/trialProfile
APPROVED_PLANNER_BACKENDS = {"openrouter:qwen/qwen3.5-35b-a3b"}  # fullCafeTrial/openRouterApproval (one trial)
CONTROLLER_METHODS = ("setup", "start", "step", "cameras", "stop")


class BindingError(RuntimeError):
    pass


def load_factory(spec: str) -> Callable:
    """'pkg.module:factory' -> callable. Import errors are binding errors (the host refuses to start)."""
    if ":" not in spec:
        raise BindingError(f"binding {spec!r} must be module:factory")
    mod, fn = spec.split(":", 1)
    try:
        m = importlib.import_module(mod)
    except Exception as e:
        raise BindingError(f"cannot import {mod}: {type(e).__name__}: {e}") from e
    f = getattr(m, fn, None)
    if not callable(f):
        raise BindingError(f"{mod} has no callable {fn}")
    return f


def _kwargs(kw: str) -> Dict[str, Any]:
    """'{"json": ...}', '@file.json' or 'k=v&k2=v2' (Windows PowerShell 5.1 strips the quotes of inline JSON arguments)."""
    if not kw:
        return {}
    if kw.startswith("@"):
        return json.loads(Path(kw[1:]).read_text(encoding="utf-8-sig"))
    if kw.lstrip().startswith("{"):
        return json.loads(kw)
    out: Dict[str, Any] = {}
    for part in kw.split("&"):
        k, sep, v = part.partition("=")
        if not sep or not k:
            raise BindingError(f"binding kwargs {kw!r}: expected k=v&k2=v2, JSON or @file")
        try:
            out[k] = json.loads(v)
        except ValueError:
            out[k] = v
    return out


def parse_bind(s: str) -> Dict[str, Any]:
    """robot=executor=module:factory[?kwargs] with kwargs as k=v&k2=v2, JSON or @file.json"""
    try:
        robot, executor, rest = s.split("=", 2)
    except ValueError:
        raise BindingError(f"--bind {s!r}: expected robot=executor=module:factory")
    spec, _, kw = rest.partition("?")
    try:
        return {"robot": robot, "executor": executor, "factory": spec, "kwargs": _kwargs(kw)}
    except BindingError:
        raise
    except Exception as e:
        raise BindingError(f"--bind {s!r}: kwargs not readable: {type(e).__name__}: {e}") from e


def jdump(path: Path, obj: Any) -> None:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str), encoding="utf-8")
    for k in range(20):                       # Windows: a reader holding the target open makes os.replace fail for a moment
        try:
            os.replace(tmp, path); return
        except PermissionError:
            if k == 19:
                raise
            time.sleep(0.01)


class Slot:
    """One robot's executor directory and its controller."""

    def __init__(self, robot: str, executor: str, ctl, run_dir: Path, journal: Callable):
        self.robot, self.executor, self.ctl = robot, executor, ctl
        self.d = Path(run_dir) / executor
        for sub in ("cmd", "res"):
            (self.d / sub).mkdir(parents=True, exist_ok=True)
        self.journal = journal
        self.busy: Optional[Dict[str, Any]] = None       # {cmd, sim_t0, wall0}
        self.done: set = {p.stem for p in (self.d / "res").glob("*.json")}
        self.n = {"cmds": 0, "ok": 0, "failed": 0}
        self.last_ready = -1e9
        self.speed_mtime = None
        self.hook_errors: Dict[str, int] = {}

    def poll_speed(self, sim_t: float) -> None:
        """<executor>/speed.json {"factor": f, "by": robot, "why": ...} written by the robot's OWN agent; applied mid-command
        through ctl.set_speed (0 = hold locally). The host only relays the robot's own instruction to its controller."""
        p = self.d / "speed.json"
        try:
            mt = p.stat().st_mtime
        except FileNotFoundError:
            return
        if mt == self.speed_mtime or not callable(getattr(self.ctl, "set_speed", None)):
            return
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
            self.ctl.set_speed(float(doc["factor"]))
            self.speed_mtime = mt
            self.journal("speed_change", robot=self.robot, factor=float(doc["factor"]), by=doc.get("by"), why=doc.get("why"), sim_t=round(sim_t, 3))
        except Exception as e:
            self.speed_mtime = mt
            self.journal("speed_error", robot=self.robot, error=f"{type(e).__name__}: {e}")

    def ready_doc(self, sim_t: float, state: Optional[str] = None) -> Dict[str, Any]:
        base = {}
        if hasattr(self.ctl, "ready"):
            try:
                base = dict(self.ctl.ready() or {})
            except Exception as e:
                base = {"state": "failed", "error": f"ready(): {type(e).__name__}: {e}"}
        doc = {"executor": self.executor, "robot": self.robot, "skills": list(base.get("skills") or getattr(self.ctl, "skills", ()) or []),
               **base, "host": "cafe_host", "t_wall": time.time(), "sim_t": round(sim_t, 3)}
        if state:
            doc["state"] = state
        doc.setdefault("state", "busy" if self.busy else "idle")
        return doc

    def write_ready(self, sim_t: float, state: Optional[str] = None) -> None:
        if getattr(self.ctl, "ready_now", False):
            self.ctl.ready_now = False
        try:
            jdump(self.d / "ready.json", self.ready_doc(sim_t, state))
        except PermissionError as e:              # a status snapshot is not worth stopping the robots for: skip this one
            self.journal("ready_write_skipped", robot=self.robot, error=str(e)[:200])
        self.last_ready = sim_t

    def next_cmd(self) -> Optional[Dict[str, Any]]:
        for p in sorted((self.d / "cmd").glob("*.json")):
            if p.stem in self.done:
                continue
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                return None                      # partially written: the bridge writes .tmp then renames, so retry next tick
        return None

    def finish(self, res: Dict[str, Any], sim_t: float) -> Dict[str, Any]:
        b = self.busy or {}
        cmd = b.get("cmd") or {}
        out = dict(res or {})
        out.setdefault("success", False)
        out.setdefault("failure_reason", None if out["success"] else "controller returned no failure_reason")
        out.update({"seq": cmd.get("seq"), "robot": self.robot, "skill": cmd.get("skill"), "params": cmd.get("params"),
                    "arm": out.get("arm", cmd.get("arm")), "sim_t0": b.get("sim_t0"), "sim_t1": round(sim_t, 4),
                    "wall_s": round(time.time() - b.get("wall0", time.time()), 2)})
        out.setdefault("t_wall", time.time())
        out["fallbacks"] = list(out.get("fallbacks") or [])
        out.setdefault("facts", []); out.setdefault("evidence", []); out.setdefault("measured", {})
        jdump(self.d / "res" / f"{cmd.get('seq')}.json", out)
        self.done.add(str(cmd.get("seq")))
        self.n["ok" if out["success"] else "failed"] += 1
        self.journal("result", robot=self.robot, seq=cmd.get("seq"), skill=cmd.get("skill"), success=out["success"],
                     failure_reason=out.get("failure_reason"), fallbacks=[f.get("id") for f in out["fallbacks"] if isinstance(f, dict)],
                     sim_t0=b.get("sim_t0"), sim_t1=round(sim_t, 4))
        self.busy = None
        return out

    def tick(self, sim_t: float, dt: float) -> None:
        ht = getattr(self.ctl, "host_tick", None)          # optional per-tick hook (e.g. G1 top-camera publication into self.d)
        if callable(ht):
            try:
                ht(sim_t, dt, self.d)
            except Exception as e:                             # contained: a controller's hook never stops the host or the robots
                key = type(e).__name__
                if key not in self.hook_errors:
                    self.journal("host_tick_error", robot=self.robot, error=f"{key}: {e}"[:300])
                self.hook_errors[key] = self.hook_errors.get(key, 0) + 1
        if self.busy is None:
            cmd = self.next_cmd()
            if cmd is None:
                return
            self.busy = {"cmd": cmd, "sim_t0": round(sim_t, 4), "wall0": time.time()}
            self.n["cmds"] += 1
            self.journal("command", robot=self.robot, seq=cmd.get("seq"), skill=cmd.get("skill"), params=cmd.get("params"), arm=cmd.get("arm"))
            self.write_ready(sim_t, "busy")
            try:
                r = self.ctl.start(cmd)
            except Exception as e:
                r = {"success": False, "failure_reason": f"controller.start raised {type(e).__name__}: {e}",
                     "fallbacks": [{"id": "HOST-EXC", "where": f"{self.robot}.start", "why": traceback.format_exc()[-600:]}]}
            if r is not None:
                self.finish(r, sim_t); self.write_ready(sim_t)
            return
        try:
            r = self.ctl.step(sim_t, dt)
        except Exception as e:
            r = {"success": False, "failure_reason": f"controller.step raised {type(e).__name__}: {e}",
                 "fallbacks": [{"id": "HOST-EXC", "where": f"{self.robot}.step", "why": traceback.format_exc()[-600:]}]}
        if r is not None:
            self.finish(r, sim_t); self.write_ready(sim_t)


class HostCore:
    def __init__(self, run_dir, bindings: List[Dict[str, Any]], scenario=None, ready_every_s: float = 1.0, required=REQUIRED_ROBOTS):
        self.required = tuple(required)
        self.run_dir = Path(run_dir); self.run_dir.mkdir(parents=True, exist_ok=True)
        self.bindings, self.scenario, self.ready_every_s = bindings, scenario, ready_every_s
        self.slots: List[Slot] = []
        self.jf = open(self.run_dir / "host_journal.jsonl", "a", encoding="utf-8")
        self.sf = open(self.run_dir / "scenario.jsonl", "a", encoding="utf-8")
        self.sim_t, self.ticks, self.wall0 = 0.0, 0, time.time()
        self.identity: Dict[str, Dict[str, str]] = {}
        self.stopped = None

    def journal(self, kind: str, **kw) -> None:
        self.jf.write(json.dumps({"kind": kind, "sim_t": round(self.sim_t, 4), "wall": round(time.time(), 3), **kw}, default=str) + "\n")
        self.jf.flush()

    def scenario_event(self, kind: str, **kw) -> None:
        """Scoring truth only (customer entered, seated at ...). Never shared memory, never a command."""
        self.sf.write(json.dumps({"kind": kind, "sim_t": round(self.sim_t, 4), "wall": round(time.time(), 3), **kw}, default=str) + "\n")
        self.sf.flush()

    def build(self, host_ctx) -> None:
        """Construct every bound controller (factory(host_ctx, **kwargs)) and check the contract and physical identity."""
        seen = {}
        for b in self.bindings:
            ctl = load_factory(b["factory"])(host_ctx, **b["kwargs"])
            missing = [m for m in CONTROLLER_METHODS if not callable(getattr(ctl, m, None))]
            if missing:
                raise BindingError(f"{b['robot']} controller {type(ctl).__name__} lacks {missing} (LIVE_CAFE.md contract)")
            self.slots.append(Slot(b["robot"], b["executor"], ctl, self.run_dir, self.journal))
            seen[b["robot"]] = b
        absent = [r for r in self.required if r not in seen]
        if absent:
            raise BindingError(f"no controller bound for {absent}; this run requires {list(self.required)}")

    def setup(self, stage, world, lab_frame) -> None:
        for s in self.slots:
            s.ctl.setup(stage, world, lab_frame)
            self.journal("setup", robot=s.robot, executor=s.executor, controller=type(s.ctl).__name__)
        if self.scenario is not None:
            self.scenario.setup(stage, world, lab_frame, self.scenario_event)
        self.check_identity()
        for s in self.slots:
            s.write_ready(0.0)

    def check_identity(self) -> None:
        clash = []
        for s in self.slots:
            ents = {}
            if hasattr(s.ctl, "entities"):
                ents = dict(s.ctl.entities() or {})
            for pid, prim in ents.items():
                cur = self.identity.setdefault(pid, {})
                cur[s.robot] = prim
        for pid, by in self.identity.items():
            if len(set(by.values())) > 1:
                clash.append({"entity": pid, "prims": by})
        jdump(self.run_dir / "identity.json", {"entities": self.identity, "clashes": clash})
        if clash:
            raise BindingError(f"physical identity clash (one pack id, several prims): {clash}")
        no_decl = [s.robot for s in self.slots if not hasattr(s.ctl, "entities")]
        if no_decl:
            self.journal("identity_undeclared", robots=no_decl, why="controller has no entities(); same-object identity cannot be checked for it")

    def tick(self, sim_t: float, dt: float) -> bool:
        """One control tick. Returns False once STOP exists (run dir or any executor dir)."""
        self.sim_t, self.ticks = sim_t, self.ticks + 1
        if self.scenario is not None:
            try:
                self.scenario.step(sim_t, dt)
            except Exception as e:
                self.journal("scenario_error", error=f"{type(e).__name__}: {e}")
        for s in self.slots:
            s.poll_speed(sim_t)
            s.tick(sim_t, dt)
            if sim_t - s.last_ready >= self.ready_every_s or getattr(s.ctl, "ready_now", False):   # also while busy; ready_now: a scan
                s.write_ready(sim_t)                                    # just noted person sightings (perceptionGaps 3), publish them now
        stop = [p for p in [self.run_dir / "STOP"] + [s.d / "STOP" for s in self.slots] if p.exists()]
        if stop:
            self.stopped = str(stop[0]); return False
        return True

    def stop(self, reason: str) -> Dict[str, Any]:
        for s in self.slots:
            if s.busy is not None:
                s.finish({"success": False, "failure_reason": f"host stopped ({reason}) while the command was running",
                          "fallbacks": [{"id": "HOST-STOP", "where": "cafe_host", "why": reason}]}, self.sim_t)
            try:
                s.ctl.stop()
            except Exception as e:
                self.journal("stop_error", robot=s.robot, error=str(e)[:300])
            s.write_ready(self.sim_t, "stopped")
        if self.scenario is not None and hasattr(self.scenario, "stop"):
            self.scenario.stop()
        wall = time.time() - self.wall0
        rep = {"reason": reason, "sim_t": round(self.sim_t, 3), "wall_s": round(wall, 1), "ticks": self.ticks,
               "real_time_factor": round(self.sim_t / wall, 3) if wall > 0 else None,
               "robots": {s.robot: {"executor": s.executor, "controller": type(s.ctl).__name__, **s.n} for s in self.slots},
               "identity": self.identity}
        jdump(self.run_dir / "host_report.json", rep)
        self.jf.close(); self.sf.close()
        return rep


# ------------------------------------------------------------------ stage checks (pxr only; usable before and inside Kit)
def stage_asset_report(usd: str, max_layers: int = 400) -> Dict[str, Any]:
    """Every reference / payload / sublayer in the stage's LOCAL layers, followed recursively: local paths that do not exist on
    this machine are 'missing' (the stage silently loads without them), absolute local paths are 'machine_specific', remote URLs
    are resolved by Kit at run time and only listed."""
    import os
    from pxr import Sdf
    seen, todo = set(), [os.path.abspath(os.path.expanduser(usd))]
    missing, absolute, remote = [], [], set()
    while todo and len(seen) < max_layers:
        lp = todo.pop()
        if lp in seen:
            continue
        seen.add(lp)
        lay = Sdf.Layer.FindOrOpen(lp)
        if lay is None:
            missing.append({"layer": lp, "asset": lp, "from": None}); continue
        base = os.path.dirname(lp)
        found = [(None, s) for s in lay.subLayerPaths]

        def visit(path):
            spec = lay.GetObjectAtPath(path)
            if isinstance(spec, Sdf.PrimSpec):
                for lst in (spec.referenceList, spec.payloadList):
                    for it in list(lst.prependedItems) + list(lst.explicitItems) + list(lst.appendedItems) + list(lst.addedItems):
                        if it.assetPath:
                            found.append((str(path), it.assetPath))
        lay.Traverse(Sdf.Path.absoluteRootPath, visit)
        for prim, a in found:
            if "://" in a or a.startswith("omniverse:"):
                remote.add(a); continue
            full = a if (os.path.isabs(a) or a.startswith("/")) else os.path.normpath(os.path.join(base, a))
            if os.path.isabs(a) or a.startswith("/"):
                absolute.append({"layer": lp, "prim": prim, "asset": a})
            if not os.path.exists(full):
                missing.append({"layer": lp, "prim": prim, "asset": a})
            elif full.lower().endswith((".usd", ".usda", ".usdc")):
                todo.append(os.path.abspath(full))
    return {"layers_checked": len(seen), "missing": missing, "machine_specific": absolute, "remote": sorted(remote)}


def stage_physics_issues(stage) -> Dict[str, Any]:
    """Nested articulation roots (PhysX refuses them: 'Nested articulation roots are not allowed') and physics scenes brought in
    by assets (a second scene makes 'Physics scenes stepping is not the same'). Pure inspection."""
    from pxr import UsdPhysics
    roots = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    rp = {str(p.GetPath()) for p in roots}
    nested = [str(p.GetPath()) for p in roots if any(str(p.GetPath()).startswith(r + "/") for r in rp)]
    scenes = [str(p.GetPath()) for p in stage.Traverse() if p.IsA(UsdPhysics.Scene) and p.IsActive()]
    stray = [s for s in scenes if s.startswith(("/World/Props/", "/World/Robots/", "/World/People/", "/World/XArmStation/"))]
    return {"nested_articulation_roots": nested, "physics_scenes": scenes, "asset_physics_scenes": stray}


def fix_stage_physics(stage) -> Dict[str, Any]:
    """Host asset fix (journalled as asset_fixes, listed in the run report): on the current edit target (the session layer)
    remove ArticulationRootAPI from nested roots and deactivate physics scenes that came with assets. Same fix the station
    collector applies to the D00154 espresso asset (tools/datagen/collect.py)."""
    from pxr import UsdPhysics
    iss = stage_physics_issues(stage)
    for p in iss["nested_articulation_roots"]:
        stage.GetPrimAtPath(p).RemoveAPI(UsdPhysics.ArticulationRootAPI)
    for p in iss["asset_physics_scenes"]:
        stage.GetPrimAtPath(p).SetActive(False)
    return {"removed_nested_articulation_roots": iss["nested_articulation_roots"], "deactivated_asset_physics_scenes": iss["asset_physics_scenes"],
            "active_physics_scenes": [s for s in iss["physics_scenes"] if s not in iss["asset_physics_scenes"]]}


# ------------------------------------------------------------------ preflight (no Kit): the machine-checkable readiness list
def preflight(usd: str, binds: List[str], scenario: Optional[str], run_spec: Dict[str, Any], check_services: bool = False,
              required=None) -> Dict[str, Any]:
    """Every item: {id, ok, detail, owner}. The Kit host refuses to start unless all required items pass."""
    items = []

    def add(i, ok, detail, owner):
        items.append({"id": i, "ok": bool(ok), "detail": detail, "owner": owner})

    add("usd", Path(os.path.expanduser(usd or "")).exists(), f"coffee_lab stage {usd}", "core (built scene on the laptop)")
    if Path(os.path.expanduser(usd or "")).exists():
        try:                                       # every referenced asset must exist on THIS machine (a missing robot loads silently)
            ar = stage_asset_report(usd)
            add("stage_assets", not ar["missing"],
                f"{ar['layers_checked']} local layers; missing {ar['missing'][:6]}; machine-specific absolute {[x['asset'] for x in ar['machine_specific']][:6]}; "
                f"{len(ar['remote'])} remote (resolved by Kit at run time)", "core / coffee_env build")
        except Exception as e:
            add("stage_assets", False, f"cannot check references: {type(e).__name__}: {e} (pxr needed)", "core")
        try:
            from pxr import Usd
            iss = stage_physics_issues(Usd.Stage.Open(os.path.expanduser(usd)))
            add("stage_physics", True, f"host fixes at load (session layer, listed in asset_fixes): nested articulation roots {iss['nested_articulation_roots']}, "
                f"asset physics scenes {iss['asset_physics_scenes']}; scenes {iss['physics_scenes']}", "core")
        except Exception as e:
            add("stage_physics", False, f"cannot inspect physics: {type(e).__name__}: {e}", "core")
    parsed = []
    for s in binds:
        try:
            parsed.append(parse_bind(s))
        except Exception as e:
            add("bind_syntax", False, str(e), "core")
    owners = {"xarm7_bimanual": "xarmPrimitives (in-process station controller on xarm_station.usda)",
              "g1": "g1Executor (G1Body binding for G1CafeController 338a831)",
              "go2": "go2Team (in-process Go2 controller split from go2_customer_executor.py)"}
    required = tuple(required or run_spec.get("robots") or REQUIRED_ROBOTS)
    cafe_trial = run_spec.get("experiment", "cafe_trial") == "cafe_trial"
    for r in required:
        b = next((x for x in parsed if x["robot"] == r), None)
        if b is None:
            add(f"bind_{r}", False, f"no --bind for {r}", owners[r]); continue
        try:
            f = load_factory(b["factory"])
            pf = getattr(f, "preflight", None)
            kw = dict(b["kwargs"])
            if callable(pf):                       # the built stage goes to binding preflights that take it (usd= or **kwargs)
                import inspect
                ps = inspect.signature(pf).parameters
                if "usd" in ps or any(p.kind is p.VAR_KEYWORD for p in ps.values()):
                    kw.setdefault("usd", usd)
            why = pf(**kw) if callable(pf) else None
            add(f"bind_{r}", not why, why or b["factory"], owners[r])
        except BindingError as e:
            add(f"bind_{r}", False, str(e), owners[r])
    if scenario:
        try:
            load_factory(scenario); add("scenario", True, scenario, "go2Team (host-side customer arrival, no memory writes)")
        except BindingError as e:
            add("scenario", False, str(e), "go2Team (host-side customer arrival, no memory writes)")
    else:
        add("scenario", False, "no --scenario: nobody enters the cafe", "go2Team (host-side customer arrival, no memory writes)")
    ff = shutil.which("ffmpeg") or os.environ.get("CROSSBOT_FFMPEG")
    if not ff:
        try:
            import imageio_ffmpeg
            ff = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            ff = None
    add("ffmpeg", bool(ff), ff or "no ffmpeg (1x video cannot be encoded)", "core")
    # goal-only policy on the team launcher arguments that will be used with this host
    req = run_spec.get("request", "none")
    add("goal_only_request", req in ("none", "", None), f"launcher --request {req!r} (must be none: the customer's arrival is the only trigger)", "core")
    add("no_seeded_destination", not run_spec.get("scenario") and not run_spec.get("events"),
        "launcher --scenario/--events empty (no pre-seeded sitting_at or privileged events)", "core")
    add("strict_live", run_spec.get("backend") == "live" and set(run_spec.get("routes", {})) >= set(REQUIRED_ROBOTS),
        f"--backend live with routes for all three robots: {run_spec.get('routes')}", "core")
    add("layout_priors", run_spec.get("layout_priors") in ("pack", "none"),
        f"--layout-priors {run_spec.get('layout_priors')} (pack = static fixtures/map only, labelled 'layout'; no people)", "core / Dhruv decision")
    approved = APPROVED_PLANNER_BACKENDS
    add("planner_backend", run_spec.get("planner_backend") in approved,
        f"planner backend {run_spec.get('planner_backend')!r}; approved for this one trial: {sorted(approved)} (no fallback, no automatic retries)",
        "coordinator (approval recorded in fullCafeTrial/openRouterApproval)")
    prof = run_spec.get("trial_profile")
    try:
        from ....core.envpack import load_envpack
        pk = load_envpack(run_spec.get("env_pack") or "coffee_lab", prof or "")
        ok_prof = prof in ACCEPTED_PROFILES and pk.profile == prof
        detail = f"trial profile {prof!r} (accepted: {ACCEPTED_PROFILES!r}); serve_coffee success {pk.handovers['serve_coffee'].success}"
    except Exception as e:
        ok_prof, detail = False, f"trial profile {prof!r}: {type(e).__name__}: {e}"
    add("trial_profile", ok_prof, detail, "core")
    ns_ = str(run_spec.get("namespace") or "")
    add("memory_namespace", ns_.startswith("test:agent_teams:") and bool(run_spec.get("memory_env")),
        f"namespace {ns_!r} (launcher --ns must equal it), memory env {run_spec.get('memory_env')!r}", "core / launching chat")
    ov = run_spec.get("overlays") or []
    sb = run_spec.get("single_branch") or {}
    cc = str(run_spec.get("core_commit") or "")
    if sb:                                   # everything on one integration branch: the exact pushed, clean commit, no overlays
        ok_sb = (len(cc) == 40 and sb.get("commit") == cc and bool(sb.get("branch")) and sb.get("clean") is True
                 and sb.get("pushed") is True and not ov)
        add("pinned_overlays", ok_sb, f"single branch {sb.get('branch')!r} @ {cc!r}; clean={sb.get('clean')} pushed={sb.get('pushed')}; "
            f"overlays {len(ov)} (must be 0)", "integration")
    else:
        bad = [o for o in ov if not (isinstance(o, dict) and o.get("path") and o.get("branch") and len(str(o.get("commit") or "")) == 40)]
        add("pinned_overlays", bool(ov) and not bad and len(cc) == 40,
            f"core {run_spec.get('core_commit')!r}; {len(ov)} overlay(s) pinned to full SHAs" + (f"; unpinned: {bad}" if bad else ""), "core")
    if check_services:
        env = Path(os.path.expanduser(run_spec.get("neo4j_env") or "~/.crossbot/neo4j.env"))
        add("neo4j_env", env.exists(), str(env), "core")
        # live services: cafe_services.py (team venv, run by the launcher moments before) wrote the report; Kit's python does
        # not need the Neo4j driver or ssh. A missing, stale or other-namespace report fails closed.
        rp = run_spec.get("services_report")
        try:
            rep = json.loads(Path(os.path.expanduser(rp)).read_text(encoding="utf-8")) if rp else None
        except Exception as e:
            rep = None; add("services", False, f"services report {rp}: {type(e).__name__}: {e}", "integration (cafe_services.py)")
        if rp and rep is not None:
            age = time.time() - float(rep.get("t", 0))
            fresh = age <= 900 and rep.get("namespace") == run_spec.get("namespace")
            add("services_fresh", fresh, f"{rp}: age {age:.0f} s (max 900), namespace {rep.get('namespace')!r}", "integration (cafe_services.py)")
            for it in rep.get("items") or []:
                add(str(it.get("id")), bool(it.get("ok")), str(it.get("detail")), str(it.get("owner")))
        elif not rp:
            add("services", False, "run_spec has no services_report (launcher runs crossbot.agents.team.core.cafe_services first)",
                "integration (tools/e2e/run_cafe.ps1)")
    if not cafe_trial:                       # e.g. the G1+Go2 rendezvous: the cafe-trial launcher/profile checks do not apply
        cafe_only = {"scenario", "goal_only_request", "no_seeded_destination", "strict_live", "layout_priors", "planner_backend",
                     "trial_profile", "pinned_overlays"}
        items = [i for i in items if i["id"] not in cafe_only]
        add("experiment", True, f"experiment {run_spec.get('experiment')!r}; robots {list(required)}; cafe-trial-only checks skipped", "core")
    return {"ok": all(i["ok"] for i in items), "items": items, "t": time.time()}
