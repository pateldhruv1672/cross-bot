"""--pack continuous driver for tools/datagen/multitable.py (collector-throughput fix A). NOT a standalone script:
multitable.py exec()s this file in its own module globals after building the tables, so it uses exactly the same
prepare_table / start_episode / table_run / finalize_table / home_all helpers as the barrier loop.

Per lighting epoch (crossbot.datagen.packing.epochs): timeline stop -> reset every table for the epoch's first
generation -> one stage-wide light -> play (identical to a barrier batch start). Then, whenever a table's episode
ends, it is finalized at once; at the next record tick (tick % SUB == 0, so its 15 Hz record steps coincide with the
scheduler's render ticks exactly as in barrier mode) ONLY that table is reset while the others keep playing:
T.reset (objects/fixtures/appearance), both arms to the post-play joint state of the run with HOME arm joints, gripper
open and zero joint velocities, the machine articulation to its post-play joint state with zero velocities, then a
new Episode/greenlet for its next generation. Warm-up flush renders are shared by the tables that finish warm-up in
the same round. Every start/end is logged (kind=pack) with table, generation, job name and tick.
Known, measured-not-assumed differences vs barrier mode: (1) prims are created while PhysX is playing instead of
across a timeline stop/play (checked by tools/datagen/collector_throughput/invariance_check.py); (2) with
--light-epoch != 1 the stage light of generations after an epoch's first is not that generation's barrier draw
(recorded per episode in meta.multitable.packing)."""
from crossbot.datagen import packing as PK

if a.light_epoch < 0:
    raise SystemExit("--light-epoch must be >= 0")
PS = PK.PackState(GENS, [c.i for c in ctxs], a.light_epoch, CL.SUB)
INIT_ARM_Q, INIT_MACH_Q, MACH = {}, {}, {}
GEN_ROWS = {g: [] for g in GENS}; GEN_TRK = {g: 0 for g in GENS}; GEN_DONE = set()
P_STEP, P_RENDER, P_ROUND = [], [], []
busy = TP.BusyMeter(a.tables); total_ticks = 0; idle_ticks = 0; t_run = time.time(); mem_min = 1e9
log("pack_config", generations=GENS, light_epoch=a.light_epoch, epochs=PS.epoch_list, sub=CL.SUB,
    per_table_order=PK.barrier_order(GENS, [c.i for c in ctxs]), jobs={str(g): {str(c.i): config.Job(*job_for(g, c.i)[:2], job_for(g, c.i)[3], "?").name for c in ctxs} for g in GENS})


def _machine_view(c):
    if c.i not in MACH:
        MACH[c.i] = Articulation(c.T.machine_path + "/asset")
    return MACH[c.i]


def capture_init_state(eps):
    """Post-play joint state of every arm and machine (= the authored state a barrier batch starts from)."""
    for i, ep in eps.items():
        for s, cc in ep.ctl.items():
            INIT_ARM_Q[(i, s)] = np.asarray(cc.q(), float).copy()
        mv = _machine_view(ctxs[i])
        INIT_MACH_Q[i] = np.asarray(mv.get_dof_positions().numpy(), float).reshape(1, -1).copy()


def reset_table_state(i, ep):
    """Packed refill of table i while playing: arms to the run's post-play joint state with HOME arm joints and an open
    gripper (what home_all() sets after a barrier play) and ZERO joint velocities; machine joints to their post-play
    state with zero velocities."""
    for s, cc in ep.ctl.items():
        full = INIT_ARM_Q[(i, s)].copy(); full[cc.arm_idx] = CL.HOME; full[cc.grip_idx] = 0.0
        cc.a.set_dof_positions(full.reshape(1, -1)); cc.a.set_dof_position_targets(full.reshape(1, -1))
        cc.a.set_dof_velocities(np.zeros((1, full.size)))
    mv = _machine_view(ctxs[i]); q0 = INIT_MACH_Q[i]
    mv.set_dof_positions(q0); mv.set_dof_velocities(np.zeros_like(q0))


def gen_dir(g):
    d = OUT / f"batch_{g:03d}"; d.mkdir(exist_ok=True); return d


def maybe_write_generation(g):
    global kit_off, stop_reason
    if g in GEN_DONE or not PS.generation_complete(g):
        return
    GEN_DONE.add(g); rows = sorted(GEN_ROWS[g], key=lambda r: r["table"])
    kit_off, hits = scan_kit_log(KIT_LOG, kit_off)
    stats = {"batch": g, "packed": True, "n": len(rows), "ok": sum(1 for r in rows if r.get("ok")), "tracking_failures": GEN_TRK[g],
             "kit_error_count": len(hits), "kit_errors": hits[:20], "mem_end": meminfo(), "stop_reason": stop_reason,
             "note": "--pack continuous: tables run this generation at different times; timing is run-level (packed_stats.json)"}
    (gen_dir(g) / "summary.json").write_text(json.dumps({"stats": stats, "episodes": rows}, indent=1, default=str))
    log("batch_done", **stats)
    if hits:
        stop_reason = stop_reason or f"{len(hits)} GPU/render error lines in the Kit log"
    if GEN_TRK[g] >= 2:
        stop_reason = stop_reason or f"tracking failures on {GEN_TRK[g]} tables"
    if stop_reason:
        PS.stop()


def write_packed_stats(final=False):
    st = {"packed": True, "final": final, "generations": GENS, "light_epoch": a.light_epoch, "epochs": PS.epoch_list, "ticks": total_ticks,
          "idle_alignment_ticks": idle_ticks, "sim_s": round(total_ticks / CL.PHYS_HZ, 2), "wall_s": round(time.time() - t_run, 1),
          "physics_step_ms": {"p50": pct(P_STEP, 50), "p95": pct(P_STEP, 95)}, "render_ms": {"p50": pct(P_RENDER, 50), "p95": pct(P_RENDER, 95), "n": len(P_RENDER)},
          "round_ms_incl_experts_record_planner": {"p50": pct(P_ROUND, 50), "p95": pct(P_ROUND, 95), "max": pct(P_ROUND, 100)},
          "sums_s": {"physics": round(sum(P_STEP) / 1e3, 3), "render": round(sum(P_RENDER) / 1e3, 3), "rounds": round(sum(P_ROUND) / 1e3, 3)},
          "table_busy_fraction": busy.fraction(), "mem_end": meminfo(), "mem_min_avail_gib": mem_min if mem_min < 1e9 else None,
          "ok": sum(1 for g in GENS for r in GEN_ROWS[g] if r.get("ok")), "n": sum(len(GEN_ROWS[g]) for g in GENS),
          "stop_reason": stop_reason, "events": [list(e) for e in PS.events], "instrument": instr_stats(busy)}
    (OUT / "packed_stats.json").write_text(json.dumps(st, indent=1, default=str))
    return st


def start_table(c, g, prepared, lighting, light_table, tick, epoch_first_gen):
    j, sc, fill = prepared
    packing = {"mode": "continuous", "generation": g, "epoch": PS.e, "epoch_generations": PS.epoch, "start_tick_in_epoch": tick,
               "lighting_epoch_draw": {"table": light_table, "generation": epoch_first_gen},
               "lighting_is_barrier_draw": g == epoch_first_gen,
               "note": "job identity (task, variant, index, seed, split, fill, scale) == barrier batch g, table i; lighting = epoch draw"}
    ep, w = start_episode(c, g, j, sc, fill, lighting, light_table, gen_dir(g), packing=packing)
    gl = greenlet.greenlet(lambda c=c, ep=ep: table_run(c, ep), parent=SCHED)
    PS.started(c.i, g, tick); log_quiet("pack", event="start", table=c.i, generation=g, job=j.name, tick=tick, epoch=PS.e, total_tick=total_ticks)
    return ep, w, gl, j, fill


def take_next(i, tick):
    """Prepare table i's next generation of this epoch; a sampler error skips that job (barrier mode leaves the table
    idle for that batch) and tries the table's following generation. Returns (generation, (job, scene, fill)) or None."""
    while True:
        g = PS.next_gen(i)
        if g is None:
            return None
        CUR["batch"] = g; t0 = time.perf_counter(); p = prepare_table(ctxs[i], g); TIMER.add("prepare_table", time.perf_counter() - t0)
        if p is not None:
            return g, p
        PS.skipped(i, g, tick, "sampler_error"); maybe_write_generation(g)


if not globals().get("PACKED_HELPERS_ONLY", False):     # multitable_probe.py reuses only the helpers above
    run = True
    while run and not stop_reason:
        tl.stop(); app.update()
        prepared = {}
        for c in ctxs:
            x = take_next(c.i, 0)
            if x is not None:
                prepared[c.i] = x
        if not prepared:
            for g in GENS:
                maybe_write_generation(g)
            run = PS.advance(); continue
        light_table = min(prepared); epoch_first_gen = prepared[light_table][0]
        lighting = prepared[light_table][1][1]["lighting"]; ctxs[0].T.apply_lighting(lighting)
        log("phase", name="epoch_play", epoch=PS.e, generations=PS.epoch, light_table=light_table); tl.play(); app.update(); app.update()
        eps, gls, writers, cur = {}, {}, {}, {}
        for i, (g, p) in sorted(prepared.items()):
            CUR["batch"] = g
            eps[i], writers[i], gls[i], jj, ff = start_table(ctxs[i], g, p, lighting, light_table, 0, epoch_first_gen); cur[i] = (g, jj, ff)
        if not INIT_ARM_Q:
            capture_init_state(eps)
        home_all(eps)
        log("batch_start", batch=f"epoch{PS.e}", tables={i: cur[i][1].name for i in eps}, mem=meminfo())
        alive = set(gls); tick = 0; abort_tick = None
        while True:
            # packed refills: only at record ticks (tick % SUB == 0), only idle tables with a job left in this epoch
            for i, _g in PS.refills(tick):
                t0 = time.perf_counter(); x = take_next(i, tick)
                if x is None:
                    continue
                g, p = x; c = ctxs[i]
                eps[i], writers[i], gls[i], jj, ff = start_table(c, g, p, lighting, light_table, tick, epoch_first_gen); cur[i] = (g, jj, ff)
                reset_table_state(i, eps[i]); alive.add(i); TIMER.add("refill_total", time.perf_counter() - t0)
            if not alive:
                if not PS.remaining():
                    break
                SimulationManager.step(steps=1); tick += 1; total_ticks += 1; idle_ticks += 1; busy.tick(0)     # idle to the next record tick
                continue
            t_round = time.perf_counter(); vals = {}; warm = []
            for i in sorted(alive):
                install(ctxs[i]); CUR["batch"] = cur[i][0]; v = gls[i].switch()
                if v == "warm_done" and not gls[i].dead:
                    warm.append(i)
                elif not gls[i].dead:
                    vals[i] = v
                if gls[i].dead:
                    alive.discard(i); g, jj, ff = cur[i]
                    res, trk = finalize_table(i, eps[i], writers[i], v, jj, ff); GEN_ROWS[g].append(res); GEN_TRK[g] += trk
                    PS.finished(i, tick); log_quiet("pack", event="end", table=i, generation=g, job=jj.name, tick=tick, epoch=PS.e, total_tick=total_ticks, ok=res.get("ok"))
                    maybe_write_generation(g)
            if warm:                    # shared warm-up flush, then the warmed tables take their first expert step THIS round
                for _ in range(4):
                    RenderingManager.render(); [rg.fetch() for i in warm for rg in ctxs[i].rigs.values()]
                for i in warm:
                    install(ctxs[i]); CUR["batch"] = cur[i][0]; v = gls[i].switch()
                    if gls[i].dead:
                        alive.discard(i); g, jj, ff = cur[i]
                        res, trk = finalize_table(i, eps[i], writers[i], v, jj, ff); GEN_ROWS[g].append(res); GEN_TRK[g] += trk
                        PS.finished(i, tick); log_quiet("pack", event="end", table=i, generation=g, job=jj.name, tick=tick, epoch=PS.e, total_tick=total_ticks, ok=res.get("ok"))
                        maybe_write_generation(g)
                    else:
                        vals[i] = v
            P_ROUND.append((time.perf_counter() - t_round) * 1e3)
            if ABORT and not PS.stopped:
                PS.stop(); stop_reason = stop_reason or ABORT
            if not vals:
                continue                # every running table ended this round: refill at this (same) tick if it is a record tick
            if set(vals.values()) != {"step"}:
                raise RuntimeError(f"scheduler desync at tick {tick}: {vals}")
            t0 = time.perf_counter(); SimulationManager.step(steps=1); P_STEP.append((time.perf_counter() - t0) * 1e3); tick += 1; total_ticks += 1
            busy.tick(len(vals))
            if tick % CL.SUB == 0 and any(eps[i].w is not None for i in vals):
                t0 = time.perf_counter(); RenderingManager.render(); P_RENDER.append((time.perf_counter() - t0) * 1e3)
            if total_ticks % 120 == 0:
                mm = meminfo(); mem_min = min(mem_min, mm["avail_gib"])
                log("tick", epoch=PS.e, tick=tick, alive=sorted(alive), gens={i: cur[i][0] for i in alive}, mem=mm,
                    render_ms_p50=round(float(np.median(P_RENDER[-32:])), 1) if P_RENDER else None, round_ms_p50=round(float(np.median(P_ROUND[-240:])), 1))
                if mm["avail_gib"] < a.min_avail_gib:
                    stop_reason = ABORT = f"memory pressure: {mm['avail_gib']} GiB available < {a.min_avail_gib}"; PS.stop()
            if ABORT and abort_tick is None:
                abort_tick = tick
            if ABORT and tick >= abort_tick + 1200 and alive:
                raise RuntimeError(f"tables {sorted(alive)} did not stop within 10 s sim after abort: {ABORT}")
            if not ABORT and any(eps[i].k >= a.max_ticks for i in alive):
                stop_reason = ABORT = f"an episode exceeded {a.max_ticks} ticks"; PS.stop()
        write_packed_stats()
        for g in GENS:
            maybe_write_generation(g)
        run = PS.advance() if not stop_reason else False
    for g in GENS:                 # generations cut short by a stop still get their summary
        if g not in GEN_DONE and GEN_ROWS[g]:
            PS.stop(); maybe_write_generation(g)
    st = write_packed_stats(final=True)
    log("pack_done", **{k: v for k, v in st.items() if k != "events"})
