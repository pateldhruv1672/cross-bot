"""Fix B acceptance on a RECORDED-DERIVED fixture (no Isaac): byte-equivalence of sync vs async D435i processing.

The recorder does not store the clean depth/right renders, so the fixture is derived from a recorded multitable
episode: rgb = recorded <rig>_rgb; clean depth = recorded <rig>_depth_mm * 1 mm (0 -> inf); right image = that depth
forward-warped by the stereo disparity f*B/Z (nearest surface wins). The real D435iRig.process (seeded per-rig
DepthObservationModel, the compiled alignment backend the collector uses) then runs over every recorded step twice:
synchronously in rig order (collect._process_frame) and through crossbot.datagen.async_record (per-rig workers,
AsyncFrameWriter), writing both with EpisodeWriter under a frozen zip clock. Result: crossbot.datagen.episode_equiv.

    python tools/datagen/collector_throughput/fixture_check.py --episode <recorded episode dir> --out <json> [--steps 24]
"""
import argparse, ast, hashlib, json, subprocess, sys, time, types
from pathlib import Path
from unittest import mock
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT)]


def stub_isaac():
    pxr = types.ModuleType("pxr"); pxr.UsdGeom = mock.MagicMock(); pxr.Gf = mock.MagicMock()
    rtx = types.ModuleType("isaacsim.sensors.experimental.rtx"); rtx.RtxCamera = mock.MagicMock(); rtx.CameraSensor = mock.MagicMock()
    for n, m in (("pxr", pxr), ("isaacsim", types.ModuleType("isaacsim")), ("isaacsim.sensors", types.ModuleType("isaacsim.sensors")),
                 ("isaacsim.sensors.experimental", types.ModuleType("isaacsim.sensors.experimental")), ("isaacsim.sensors.experimental.rtx", rtx)):
        sys.modules[n] = m


def warp_right(z, fb):
    H, W = z.shape; right = np.full_like(z, np.inf)
    ys, xs = np.nonzero(np.isfinite(z)); zz = z[ys, xs]; ur = np.rint(xs - fb / zz).astype(int); ok = (ur >= 0) & (ur < W)
    order = np.argsort(-zz[ok])                     # far first, near last: nearest surface wins
    right[ys[ok][order], ur[ok][order]] = zz[ok][order]
    return right


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--episode", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=24); ap.add_argument("--queue", type=int, default=3)
    x = ap.parse_args()
    if not (ROOT / "libalignment.so").exists():          # same build as isaac.sh, so the collector's C backend is tested
        subprocess.run(["g++", "-O3", "-ffp-contract=off", "-shared", "-fPIC", str(ROOT / "alignment.cpp"), "-o", str(ROOT / "libalignment.so")], check=True)
    stub_isaac(); import d435i_rig as R
    from crossbot.datagen import async_record as AR, episode_equiv as EQ
    from crossbot.hal.episode import EpisodeWriter
    from crossbot.hal.contract import REQUIRED_META
    src = (ROOT / "tools/datagen/collect.py").read_text()
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "_process_frame")
    ns = {}; exec(compile(ast.Module([fn], []), "collect._process_frame", "exec"), ns); sync_proc = ns["_process_frame"]
    ep = Path(x.episode).expanduser(); frames = sorted((ep / "frames").glob("*.npz"))[: x.steps]
    rows = [json.loads(l) for l in (ep / "steps.jsonl").read_text().splitlines()[: len(frames)]]
    rigs_names = [k[: -len("_rgb")] for k in np.load(frames[0]).files if k.endswith("_rgb")]
    fb = R.K["depth"]["fx"] * R.PROFILE["stereo_baseline_m"]; raws = []
    for p in frames:
        z_ = np.load(p); step = {}
        for n in rigs_names:
            d = z_[f"{n}_depth_mm"].astype(np.float32) * 1e-3; d[d <= 0] = np.inf
            step[n] = {"rgb": np.ascontiguousarray(z_[f"{n}_rgb"]), "truth": d, "right": warp_right(d, fb)}
        raws.append(step)
    seeds = {n: 1000 + k for k, n in enumerate(rigs_names)}
    meta = {k: "fixture" for k in REQUIRED_META}; out = {}; timing = {}
    frozen = time.struct_time((2026, 11, 12, 14, 30, 0, 3, 316, 0))
    for mode in ("sync", "async"):
        rigs = {}
        for n in rigs_names:
            rg = R.D435iRig.__new__(R.D435iRig); rg.path = n; rg.model = R.DepthObservationModel(R.PROFILE, seed=seeds[n]); rigs[n] = rg
        root = Path(x.out).with_suffix("") / mode; w = EpisodeWriter(str(root), "ep", dict(meta))
        if mode == "async":
            rw = AR.RigWorkers(max_inflight=x.queue); ww = AR.AsyncFrameWriter(w, x.queue); proc = rw.process_frame
        else:
            rw = None; ww = w; proc = sync_proc
        t0 = time.perf_counter(); t_submit = 0.0
        with mock.patch("time.localtime", return_value=frozen):
            for k, raw in enumerate(raws):
                t1 = time.perf_counter(); fr = {n: proc(rigs[n], raw[n]) for n in rigs_names}; t_submit += time.perf_counter() - t1
                r = rows[k]
                ww.write_step(r.get("t_wall"), r.get("arms"), fr, r.get("T_world_cam", {}), r.get("action"), r.get("t_sensor"),
                              **{kk: v for kk, v in r.items() if kk not in ("i", "t_wall", "arms", "T_world_cam", "action", "t_sensor")})
            ww.close("fixture", success=None)
        timing[mode] = {"total_s": round(time.perf_counter() - t0, 3), "record_path_s": round(t_submit, 3),
                        "async": (rw.stats() if rw else None), "writer": (ww.stats() if rw else None)}
        if rw:
            rw.close()
        out[mode] = w.dir
    res = EQ.compare_episodes(out["sync"], out["async"], ignore_row_keys=(), files=True)
    rec = {"fixture_source": str(ep), "fixture_rule": "rgb recorded; clean depth = recorded depth_mm (0 -> inf); right = forward warp by f*B/Z",
           "steps": len(frames), "rigs": rigs_names, "seeds": seeds, "alignment_backend": R.ALIGN_BACKEND, "queue": x.queue,
           "equal": res["equal"], "compare": res, "timing": timing,
           "note": "record_path_s = time the scheduler thread spends in the record path (sync: full processing; async: fetch-free submit only)."}
    Path(x.out).write_text(json.dumps(rec, indent=1, default=str))
    print(json.dumps({"equal": res["equal"], "arrays": res["arrays_compared"], "timing": timing}, default=str))
    return 0 if res["equal"] else 1


if __name__ == "__main__":
    sys.exit(main())
