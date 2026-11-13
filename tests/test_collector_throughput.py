"""Collector-throughput fixes A-D (crossbot.datagen.packing / async_record / throughput / episode_equiv, d435i_rig
color_depth flag, collect._process_frame hook). No Isaac: the real D435iRig.process / DepthObservationModel /
alignment code runs on deterministic synthetic depth scenes with pxr/isaacsim stubbed only for the import."""
import ast, json, random, sys, threading, time, types
from pathlib import Path
from unittest import mock
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
PK = pytest.importorskip("crossbot.datagen.packing")
AR = pytest.importorskip("crossbot.datagen.async_record")
TP = pytest.importorskip("crossbot.datagen.throughput")
EQ = pytest.importorskip("crossbot.datagen.episode_equiv")
from crossbot.hal.episode import EpisodeWriter


# ------------------------------------------------------------------------------------------------ A: packing order
def _simulate(gens, tables, light_epoch, sub, seed, stop_at=None, skip=()):
    """Drive PackState like multitable_packed.py with random episode lengths; returns the start log."""
    rng = random.Random(seed); ps = PK.PackState(gens, tables, light_epoch, sub); starts = []; tick_total = 0
    while True:
        remain = {}; tick = 0
        for i in tables:
            while True:
                g = ps.next_gen(i)
                if g is None:
                    break
                if (g, i) in skip:
                    ps.skipped(i, g, 0); continue
                ps.started(i, g, 0); remain[i] = rng.randint(1, 400); starts.append((ps.e, 0, i, g)); break
        while remain or ps.remaining():
            for i, g in ps.refills(tick):
                while g is not None and (g, i) in skip:
                    ps.skipped(i, g, tick); g = ps.next_gen(i) if tick % sub == 0 else None
                if g is None:
                    continue
                ps.started(i, g, tick); remain[i] = rng.randint(1, 400); starts.append((ps.e, tick, i, g))
            if stop_at is not None and tick_total >= stop_at:
                ps.stop()
            if not remain and not ps.remaining():
                break
            tick += 1; tick_total += 1
            for i in list(remain):
                remain[i] -= 1
                if remain[i] <= 0:
                    del remain[i]; ps.finished(i, tick)
        if not ps.advance():
            return ps, starts


@pytest.mark.parametrize("light_epoch", [0, 1, 2, 5])
def test_packed_runs_every_barrier_job_once_in_barrier_order(light_epoch):
    gens, tables = list(range(3, 9)), list(range(8))
    ps, starts = _simulate(gens, tables, light_epoch, 8, seed=light_epoch)
    order = PK.barrier_order(gens, tables)
    for i in tables:
        assert [g for (_, _, t, g) in starts if t == i] == order[i]      # same per-table order as the barrier version
        assert ps.done[i] == order[i]
    assert sorted((g, i) for (_, _, i, g) in starts) == sorted((g, i) for g in gens for i in tables)   # each job exactly once
    assert all(tk % 8 == 0 for (_, tk, _, _) in starts)                # refills only on record ticks
    for g in gens:
        assert ps.generation_complete(g)


def test_light_epochs_partition_generations():
    assert PK.epochs(range(6), 1) == [[0], [1], [2], [3], [4], [5]]
    assert PK.epochs(range(6), 4) == [[0, 1, 2, 3], [4, 5]]
    assert PK.epochs(range(6), 0) == [list(range(6))] == PK.epochs(range(6), 99)
    ps, starts = _simulate(list(range(6)), list(range(4)), 2, 8, seed=3)
    for (e, _, _, g) in starts:          # a generation only ever starts inside its own lighting epoch
        assert g // 2 == e


def test_light_epoch_one_is_barrier_schedule():
    ps, starts = _simulate(list(range(5)), list(range(8)), 1, 8, seed=11)
    assert all(tk == 0 for (_, tk, _, _) in starts)          # every job starts at its epoch barrier, like a batch


def test_packstate_rejects_out_of_order_and_misaligned_starts():
    ps = PK.PackState([0, 1, 2], [0, 1], 0, 8)
    ps.started(0, 0, 0)
    with pytest.raises(RuntimeError):
        ps.started(0, 1, 8)                  # still running
    ps.finished(0, 5)
    with pytest.raises(RuntimeError):
        ps.started(0, 2, 8)                  # skips generation 1
    with pytest.raises(RuntimeError):
        ps.started(0, 1, 13)                 # not a record tick
    assert ps.refills(13) == [] and (0, 1) in ps.refills(16)


def test_stop_drains_and_skips_are_counted_done():
    ps, starts = _simulate(list(range(6)), list(range(4)), 0, 8, seed=5, skip={(2, 1), (3, 1)})
    assert 2 not in [g for (_, _, t, g) in starts if t == 1] and ps.done[1] == list(range(6))
    ps2, starts2 = _simulate(list(range(6)), list(range(4)), 0, 8, seed=5, stop_at=300)
    for i in range(4):                       # a stop never reorders: every table's started jobs are a barrier prefix
        got = [g for (_, _, t, g) in starts2 if t == i]
        assert got == list(range(len(got)))
    assert len(starts2) < 24


def test_job_list_check():
    good = {"layouts": ["L0", "L1"], "generations": [[{"task": "press_button", "variant": "power", "index": 1}] * 2]}
    assert PK.check_job_list(good, {"L0", "L1"}) == []
    bad = {"layouts": ["L0", "LX"], "generations": [[{"task": "press_button", "variant": "power"}]]}
    errs = PK.check_job_list(bad, {"L0", "L1"})
    assert any("missing index" in e for e in errs) and any("1 jobs for 2 tables" in e for e in errs) and any("unknown layout LX" in e for e in errs)


def test_benchmark_job_list_is_train_only_and_deterministic():
    jl = ROOT / "docs/assets/collector_throughput/job_list_bench_v1.json"
    if not jl.exists():
        pytest.skip("benchmark job list not generated")
    from crossbot.datagen import config
    cfg = config.load(); J = json.loads(jl.read_text())
    assert PK.check_job_list(J) == []
    seen = set()
    for row in J["generations"]:
        for j in row:
            assert config.split_of(j["task"], j["variant"], j["index"], cfg["splits"]) == "train"
            assert j.get("scale", 1.0) == 1.0 and (j["task"] == "press_button" or j["variant"] == "table_to_spout")
            k = (j["task"], j["variant"], j["index"]); assert k not in seen; seen.add(k)
    sys.path.insert(0, str(ROOT / "tools/datagen/collector_throughput"))
    import make_job_list as MJ
    assert MJ.build(J["meta"]["generations"], J["meta"]["index_base"], J["layouts"]) == J      # regenerates identically


# ------------------------------------------------------------------------------------------------ B: async depth
def _stub_isaac(monkeypatch, sensors_seen=None):
    pxr = types.ModuleType("pxr"); pxr.UsdGeom = mock.MagicMock(); pxr.Gf = mock.MagicMock()
    rtx = types.ModuleType("isaacsim.sensors.experimental.rtx")

    class CameraSensor:
        def __init__(self, cam, resolution, annotators):
            if sensors_seen is not None:
                sensors_seen.append(list(annotators))
    rtx.RtxCamera = mock.MagicMock(); rtx.CameraSensor = CameraSensor
    for name, mod in (("pxr", pxr), ("isaacsim", types.ModuleType("isaacsim")), ("isaacsim.sensors", types.ModuleType("isaacsim.sensors")),
                      ("isaacsim.sensors.experimental", types.ModuleType("isaacsim.sensors.experimental")), ("isaacsim.sensors.experimental.rtx", rtx)):
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.syspath_prepend(str(ROOT))
    monkeypatch.delitem(sys.modules, "d435i_rig", raising=False)
    import d435i_rig
    return d435i_rig


def _rig(R, seed, name):
    rg = R.D435iRig.__new__(R.D435iRig); rg.path = name
    rg.model = R.DepthObservationModel(R.PROFILE, seed=seed); return rg


def _raw(k, cam, H, W):
    """Deterministic synthetic scene: back wall + tilted plane + a box, varying with frame k (clean depth, metres)."""
    yy, xx = np.indices((H, W), dtype=np.float32)
    z = np.full((H, W), 1.2 + 0.02 * cam, np.float32) + 0.0004 * yy + 0.01 * np.sin(0.3 * k)
    box = (np.abs(xx - (300 + 9 * k)) < 70) & (np.abs(yy - 240) < 60); z[box] = 0.55 + 0.01 * k
    z[:5, :20] = np.inf
    right = np.roll(z, -int(30 + k % 3), axis=1)
    rgb = ((xx[..., None] + yy[..., None] * (1 + cam) + k * 7) % 255).astype(np.uint8).repeat(3, axis=2)
    return {"rgb": rgb, "truth": z, "right": right}


def _meta_ok():
    from crossbot.hal.contract import REQUIRED_META
    return REQUIRED_META


@pytest.fixture
def rigmod(monkeypatch):
    return _stub_isaac(monkeypatch)


def _episode_pair(tmp_path, R, n_steps=5, async_kw=None, process_async=None, freeze=True):
    H, W = R.H, R.W
    raws = [{n: _raw(k, c, H, W) for c, n in enumerate(("left_wrist", "right_wrist", "bird_eye"))} for k in range(n_steps)]
    meta = {k: "x" for k in _meta_ok()}
    def mk(root):
        return EpisodeWriter(str(root), "ep", dict(meta))
    out = {}
    import collect_hook_shim as S
    for mode in ("sync", "async"):
        rigs = {n: _rig(R, 1000 + c, n) for c, n in enumerate(("left_wrist", "right_wrist", "bird_eye"))}
        w = mk(tmp_path / mode)
        if mode == "async":
            rw = AR.RigWorkers(**(async_kw or {"max_inflight": 2}))
            if process_async:
                rw.frame_fn = process_async
            ww = AR.AsyncFrameWriter(w, (async_kw or {}).get("max_inflight", 2)); proc = rw.process_frame
        else:
            ww = w; rw = None; proc = S.process_frame
        with (mock.patch("time.localtime", return_value=time.struct_time((2026, 11, 12, 14, 30, 0, 3, 316, 0))) if freeze else mock.MagicMock()):
            for k in range(n_steps):
                fr = {n: proc(rg, raws[k][n]) for n, rg in rigs.items()}
                ww.write_step(1000.0 + k, {"left": {"q": [0.1 * k] * 7, "gripper": 0.0}}, fr, {n: np.eye(4) for n in fr}, None,
                              {n: k / 15 for n in fr}, t_sim=k / 15, phase="p")
            ww.close("success", success=True)
        if rw:
            rw.close()
        out[mode] = w.dir
    return out


@pytest.fixture
def shim(monkeypatch, tmp_path):
    """collect._process_frame extracted verbatim from tools/datagen/collect.py (the module itself needs Isaac)."""
    src = (ROOT / "tools/datagen/collect.py").read_text(); tree = ast.parse(src)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_process_frame")
    mod = types.ModuleType("collect_hook_shim"); exec(compile(ast.Module([fn], []), "collect_hook_shim", "exec"), mod.__dict__)
    mod.process_frame = mod._process_frame; monkeypatch.setitem(sys.modules, "collect_hook_shim", mod)
    return mod


def test_collect_record_uses_the_process_hook():
    src = (ROOT / "tools/datagen/collect.py").read_text()
    assert "frames[n] = _process_frame(rg, raw)" in src and src.count("rg.process(raw)") == 1    # only inside the hook


def test_async_depth_byte_identical_to_sync(tmp_path, rigmod, shim):
    d = _episode_pair(tmp_path, rigmod, n_steps=5)
    r = EQ.compare_episodes(d["sync"], d["async"], ignore_row_keys=(), files=True)
    assert r["equal"], r["diffs"]
    assert r["frames"] == [5, 5] and r["arrays_compared"] == 5 * 3 * 3
    man = {m: json.loads((d[m] / "manifest.json").read_text())["files"] for m in d}
    for k, v in man["sync"].items():         # frozen clock: every frame file and steps.jsonl hash-identical
        if k != "meta.json":
            assert man["async"][k]["sha256"] == v["sha256"], k


def test_mutation_reordered_rng_stream_is_caught(tmp_path, rigmod, shim):
    calls = {}
    def reorder(rg, raw):               # a broken worker: one extra draw shifts left_wrist's noise stream from frame 2 on
        calls[rg.path] = calls.get(rg.path, 0) + 1
        if rg.path == "left_wrist" and calls[rg.path] == 2:
            rg.model.rng.normal(size=4)       # one extra draw = a shifted noise stream from here on
        f = rg.process(raw); return {"rgb": f["rgb"], "depth_mm": f["depth_mm"], "aligned_mm": f["aligned_mm"]}
    d = _episode_pair(tmp_path, rigmod, n_steps=4, process_async=reorder)
    r = EQ.compare_episodes(d["sync"], d["async"], ignore_row_keys=())
    assert not r["equal"] and any("left_wrist_depth_mm" in x for x in r["diffs"])
    assert not any("bird_eye" in x for x in r["diffs"])     # per-rig streams are independent


def test_mutation_dropped_frame_is_caught(tmp_path, rigmod, shim):
    d = _episode_pair(tmp_path, rigmod, n_steps=4)
    victim = sorted((d["async"] / "frames").glob("*.npz"))[-1]; victim.unlink()
    rows = (d["async"] / "steps.jsonl").read_text().splitlines()[:-1]
    (d["async"] / "steps.jsonl").write_text("\n".join(rows) + "\n")
    r = EQ.compare_episodes(d["sync"], d["async"], ignore_row_keys=())
    assert not r["equal"] and any("rows" in x for x in r["diffs"]) and any("frame files" in x for x in r["diffs"])


def test_rig_worker_fifo_order_and_backpressure():
    w = AR.RigWorker("r", max_inflight=2); out = []; gate = threading.Event()
    def job(k):
        if k == 0:
            gate.wait(5)
        time.sleep(random.random() * 0.003); out.append(k); return k
    f0 = w.submit(job, 0); f1 = w.submit(job, 1)
    t = threading.Thread(target=lambda: w.submit(job, 2)); t.start(); t.join(0.2)
    assert t.is_alive()                     # third submit blocks: 2 in flight (back-pressure)
    gate.set(); t.join(5); assert not t.is_alive()
    futs = [w.submit(job, k) for k in range(3, 40)]
    assert [f.result(5) for f in futs] == list(range(3, 40)) and out == list(range(40))     # strict FIFO per rig
    s = w.stats(); assert s["n"] == 40 and s["max_inflight_seen"] <= 2 and s["blocked_s"] > 0.1
    w.close()


def test_async_writer_order_flush_and_backpressure():
    from concurrent.futures import Future
    rec = []
    class FakeW:
        dir = "x"
        def write_step(self, t, arms, frames, T, act, ts, **extra):
            rec.append((t, {k: v for k, v in frames.items()}, extra.get("tag")))
        def close(self, *a, **k):
            return {"closed": len(rec)}
    aw = AR.AsyncFrameWriter(FakeW(), max_pending=2); futs = []
    for k in range(2):
        f = Future(); futs.append(f); aw.write_step(k, {}, {"c": f}, {}, None, None, tag=k)
    assert rec == []                          # nothing is written before its frames exist
    futs[1].set_result(11)
    assert rec == []                          # step 1 ready but step 0 is not: order is kept
    def later():
        time.sleep(0.15); futs[0].set_result(10)
    threading.Thread(target=later).start()
    f2 = Future(); f2.set_result(12); t0 = time.time()
    aw.write_step(2, {}, {"c": f2}, {}, None, None, tag=2)     # 3 pending > 2: blocks until step 0 resolves
    assert time.time() - t0 > 0.1 and [r[0] for r in rec] == [0, 1, 2]
    f3 = Future(); aw.write_step(3, {}, {"c": f3}, {}, None, None, tag=3)
    threading.Thread(target=lambda: (time.sleep(0.05), f3.set_result(13))).start()
    assert aw.close("success")["closed"] == 4 and rec[-1] == (3, {"c": 13}, 3)     # close() flushes everything
    with pytest.raises(RuntimeError):
        aw.write_step(4, {}, {}, {}, None, None)


def test_worker_exception_surfaces_at_write():
    rw = AR.RigWorkers(max_inflight=1, frame_fn=lambda rg, raw: 1 / 0)
    class W:
        dir = "x"
        def write_step(self, *a, **k):
            pass
        def close(self, *a, **k):
            return {}
    aw = AR.AsyncFrameWriter(W(), 1); rg = types.SimpleNamespace(path="r")
    aw.write_step(0, {}, {"c": rw.process_frame(rg, None)}, {}, None, None)
    with pytest.raises(ZeroDivisionError):
        aw.close("failure")
    rw.close()


# ------------------------------------------------------------------------------------------------ C: annotator
def test_fetch_never_reads_the_colour_depth_annotator():
    tree = ast.parse((ROOT / "d435i_rig.py").read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "D435iRig")
    reads = []
    for fn in cls.body:
        if isinstance(fn, ast.FunctionDef):
            for n in ast.walk(fn):
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "get_data":
                    sub = n.func.value; cam = sub.slice.value if isinstance(sub, ast.Subscript) else None
                    reads.append((fn.name, cam, n.args[0].value))
    assert ("fetch", "color", "rgb") in reads
    assert not [r for r in reads if r[1] == "color" and r[2] != "rgb"]
    # nothing else in the repo reads a colour-sensor depth annotator either
    for p in ROOT.rglob("*.py"):
        if "tests" in p.parts or ".venv" in str(p) or "envs/curobo" in str(p):
            continue
        s = p.read_text(errors="ignore")
        assert "sensors['color'].get_data('distance" not in s and 'sensors["color"].get_data("distance' not in s, p


def test_color_depth_flag_only_drops_that_annotator(monkeypatch):
    seen = []
    R = _stub_isaac(monkeypatch, seen)
    R.D435iRig(mock.MagicMock(), "/r", (0, 0, 0), (1, 0, 0, 0), fps=15, seed=1)
    R.D435iRig(mock.MagicMock(), "/r", (0, 0, 0), (1, 0, 0, 0), fps=15, seed=1, color_depth=False)
    assert seen[:3] == [["rgb", "distance_to_image_plane"], ["distance_to_image_plane"], ["distance_to_image_plane"]]   # default unchanged
    assert seen[3:] == [["rgb"], ["distance_to_image_plane"], ["distance_to_image_plane"]]


# ------------------------------------------------------------------------------------------------ D: instrumentation
def test_instrumented_call_same_wire_bytes_and_record():
    from multiprocessing import Pipe
    from multiprocessing.reduction import ForkingPickler
    a_, b_ = Pipe()
    msg = {"op": "plan_pose", "q": np.arange(7.0).tolist(), "goal": [0.1, 0.2, 0.3]}
    a_.send(msg); plain = b_.recv_bytes()               # what Planner.call / Connection.send put on the wire
    assert plain == bytes(ForkingPickler.dumps(msg))
    log = TP.PlannerLog()
    def svc():
        m = b_.recv(); assert m == msg; b_.send({"success": False, "status": "IK_FAIL", "_s": 0.25})
    t = threading.Thread(target=svc); t.start()
    out, rec = TP.instrumented_call(a_, msg, 5.0, log, table=3, batch=7); t.join()
    assert out == {"success": False, "status": "IK_FAIL", "_s": 0.25}
    assert rec["op"] == "plan_pose" and rec["table"] == 3 and rec["batch"] == 7 and rec["service_s"] == 0.25 and rec["status"] == "fail"
    assert rec["req_bytes"] == len(plain) and rec["wall_s"] >= 0
    out2, rec2 = TP.instrumented_call(a_, {"op": "ping"}, 0.05, log)       # nobody answers: timeout recorded
    assert out2 is None and rec2["status"] == "timeout"
    s = log.summary(); assert s["n"] == 2 and s["ops"]["plan_pose"]["status"] == {"fail": 1} and s["wall_s_by_table"]["3"] >= 0


def test_planner_status_and_busy_meter():
    assert TP.planner_status({"result": 3, "_s": 0.1}) == "result" and TP.planner_status({"success": True}) == "ok"
    assert TP.planner_status({"success": False, "error": "x"}) == "error" and TP.planner_status(5) == "result"
    b = TP.BusyMeter(8); [b.tick(8) for _ in range(10)]; [b.tick(4) for _ in range(10)]
    assert b.fraction() == 0.75
    with pytest.raises(ValueError):
        b.tick(9)
    t = TP.Timer(); t.add("x", 0.002); t.add("x", 0.004)
    assert t.summary()["x"]["n"] == 2 and t.summary()["x"]["sum_s"] == 0.006


def test_multitable_flags_default_to_old_behaviour():
    src = (ROOT / "tools/datagen/multitable.py").read_text(); tree = ast.parse(src)
    flags = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "add_argument" and n.args and isinstance(n.args[0], ast.Constant):
            kw = {k.arg: k.value for k in n.keywords}
            try:
                dflt = ast.literal_eval(kw["default"]) if "default" in kw else None
            except ValueError:
                dflt = ast.unparse(kw["default"])
            flags[n.args[0].value] = (dflt, kw.get("action") and kw["action"].value)
    assert flags["--pack"][0] == "barrier" and flags["--async-depth"][1] == "store_true" and flags["--instrument"][1] == "store_true"
    assert flags["--drop-color-depth-annotator"][1] == "store_true" and flags["--pause-finished-renders"][1] == "store_true"
    assert flags["--job-list"][0] == "" and flags["--require-split"][0] == ""
    # collect.py re-parses sys.argv with parse_known_args: no new flag may prefix-match one of its options
    csrc = ast.parse((ROOT / "tools/datagen/collect.py").read_text())
    copts = [n.args[0].value for n in ast.walk(csrc) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "add_argument" and n.args and isinstance(n.args[0], ast.Constant)]
    for f in ("--job-list", "--require-split", "--pack", "--light-epoch", "--async-depth", "--async-depth-queue", "--drop-color-depth-annotator", "--pause-finished-renders", "--instrument"):
        assert not [o for o in copts if o.startswith(f)], f
