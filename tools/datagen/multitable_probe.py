"""--stage probe for tools/datagen/multitable.py (collector-throughput acceptance probes; no recording). NOT a
standalone script: multitable.py exec()s it in its own globals after building the tables. Writes --probe-out (npz +
json). One probe per Isaac launch, so repeated launches give the run-to-run determinism floor.

--probe invariance (fix A): every table gets generation 0 of the job list (same reset/lighting/play as a barrier
batch, no expert); every arm follows a deterministic joint sinusoid (phase per table) for --probe-ticks physics steps,
rendering every SUB ticks like the collector. With --probe-reset table0, at --probe-reset-tick table 0 alone is reset
to generation 1 with the REAL packed refill path (multitable_packed.py: prepare_table + new Episode +
reset_table_state) while the others keep playing. Per tick it stores, for every table: arm joint positions and
velocities, machine joint positions, every scene object's rigid-body position/orientation. Compare a table0 run with a
none run (perturbation of untouched tables) and two none runs (determinism floor).

--probe render (fix C): arms held at HOME, every SUB ticks one render and a fetch() of every rig; stores sha256 per
(frame, rig, stream) for rgb / truth (depth imager) / right, plus the final frame's arrays. Run with and without
--drop-color-depth-annotator, twice each."""
import hashlib
PACKED_HELPERS_ONLY = True
exec(compile((ROOT / "tools/datagen/multitable_packed.py").read_text(), "multitable_packed.py", "exec"))
from omni.physx import get_physx_interface
PX = get_physx_interface()
pout = Path(a.probe_out).expanduser(); pout.parent.mkdir(parents=True, exist_ok=True)
tl.stop(); app.update()
prepared = {}
for c in ctxs:
    pp = prepare_table(c, GENS[0])
    if pp is None:
        raise SystemExit(f"probe: sampler error on table {c.i}")
    prepared[c.i] = pp
lighting = prepared[0][1]["lighting"]; ctxs[0].T.apply_lighting(lighting)
tl.play(); app.update(); app.update()
eps = {}
for c in ctxs:
    install(c); eps[c.i] = CL.Episode(prepared[c.i][0], prepared[c.i][1], None)
capture_init_state(eps); home_all(eps)
obj_paths = {c.i: [f"{c.T.task_path}/{o['id']}" for o in prepared[c.i][1]["objects"]] for c in ctxs}


def snap(i):
    ep = eps[i]; row = []
    for s in sorted(ep.ctl):
        cc = ep.ctl[s]
        row += list(np.asarray(cc.q(), float)); row += list(np.asarray(cc.a.get_dof_velocities().numpy(), float).ravel())
    row += list(np.asarray(_machine_view(ctxs[i]).get_dof_positions().numpy(), float).ravel())
    for p in obj_paths[i]:
        t = PX.get_rigidbody_transformation(p); row += list(t["position"]) + list(t["rotation"])
    return np.asarray(row, float)


info = {"probe": a.probe, "reset": a.probe_reset, "ticks": a.probe_ticks, "reset_tick": a.probe_reset_tick, "tables": a.tables, "code": CODE,
        "flags": THROUGHPUT_FLAGS, "jobs": {c.i: prepared[c.i][0].name for c in ctxs}, "objects": obj_paths, "physx": PHYSX_GPU}
t0w = time.time()
if a.probe == "invariance":
    traces = {i: [] for i in eps}; reset_info = None
    for k in range(a.probe_ticks):
        if a.probe_reset == "table0" and k == a.probe_reset_tick:
            c0 = ctxs[0]; pp = prepare_table(c0, GENS[1])
            if pp is None:
                raise SystemExit("probe: sampler error on table 0 generation 1")
            install(c0); eps[0] = CL.Episode(pp[0], pp[1], None); reset_table_state(0, eps[0])
            obj_paths[0] = [f"{c0.T.task_path}/{o['id']}" for o in pp[1]["objects"]]
            reset_info = {"tick": k, "job": pp[0].name, "objects": obj_paths[0]}
        elif a.probe_reset in ("views", "prims", "writes") and k == a.probe_reset_tick:     # decomposition of the refill path
            c0 = ctxs[0]; install(c0)
            if a.probe_reset == "views":       # only new tensor views (what a new Episode creates)
                _v = {s: CL._make_ctl(p) for s, p in CL.arms.items()}; _m = Articulation(c0.T.machine_path + "/asset")
            elif a.probe_reset == "prims":     # only the USD prim reset of table 0 (objects/fixtures/appearance)
                pp = prepare_table(c0, GENS[1]); obj_paths[0] = [f"{c0.T.task_path}/{o['id']}" for o in pp[1]["objects"]]
            else:                              # only joint-state writes through the EXISTING views
                reset_table_state(0, eps[0])
            reset_info = {"tick": k, "variant": a.probe_reset}
        for i, ep in eps.items():
            for s, cc in ep.ctl.items():
                q = CL.HOME.copy(); ph = 0.37 * i + (0.0 if s == "left" else 1.1)
                q[0] += 0.25 * math.sin(2 * math.pi * 0.4 * k / CL.PHYS_HZ + ph); q[1] += 0.15 * math.sin(2 * math.pi * 0.25 * k / CL.PHYS_HZ + ph)
                q[3] += 0.20 * math.sin(2 * math.pi * 0.3 * k / CL.PHYS_HZ + ph)
                cc.apply(q, 0.0)
        SimulationManager.step(steps=1)
        if (k + 1) % CL.SUB == 0:
            RenderingManager.render()
        for i in eps:
            traces[i].append(snap(i))
    arrs = {}
    for i, v in traces.items():          # table 0's state vector changes length at its reset (new objects): split segments
        if len({len(x) for x in v}) == 1:
            arrs[f"t{i}"] = np.stack(v)
        else:
            arrs[f"t{i}_pre"] = np.stack(v[: a.probe_reset_tick]); arrs[f"t{i}_post"] = np.stack(v[a.probe_reset_tick:])
    np.savez_compressed(str(pout) + ".npz", **arrs)
    info["reset_info"] = reset_info
    info["valid_new_objects"] = None if not reset_info else [bool(np.all(np.isfinite(PX.get_rigidbody_transformation(p)["position"]))) for p in obj_paths[0]]
elif a.probe == "render":
    hashes = []; last = {}
    for k in range(a.probe_ticks):
        for i, ep in eps.items():
            for s, cc in ep.ctl.items():
                cc.apply(CL.HOME, 0.0)
        SimulationManager.step(steps=1)
        if (k + 1) % CL.SUB == 0:
            RenderingManager.render(); row = {}
            for c in ctxs:
                for n, rg in c.rigs.items():
                    raw = rg.fetch()
                    if raw is None:
                        row[f"t{c.i}/{n}"] = None; continue
                    row[f"t{c.i}/{n}"] = {s_: hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()[:16] for s_, v in raw.items()}
                    last[f"t{c.i}_{n}"] = raw
            hashes.append(row)
    np.savez_compressed(str(pout) + ".npz", **{f"{kk}__{s_}": v for kk, d in last.items() for s_, v in d.items()})
    info["frame_hashes"] = hashes
kit_off, hits = scan_kit_log(KIT_LOG, kit_off)
info.update({"wall_s": round(time.time() - t0w, 1), "kit_error_count": len(hits), "kit_errors": hits[:20], "mem": meminfo()})
Path(str(pout) + ".json").write_text(json.dumps(info, indent=1, default=str))
log("probe_done", out=str(pout), kit_error_count=len(hits))
