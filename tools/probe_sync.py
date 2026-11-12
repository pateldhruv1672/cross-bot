"""Measures whether camera data returned after app.update() shows the CURRENT or an EARLIER pose.
A world-mounted D435i rig looks straight down at the table; its height alternates between two values every update.
The centre depth of the returned frame tells which height was rendered -> lag in updates. Also times read() stages.
Run with --async-off to test synchronous rendering settings. Writes JSON to stdout and runs/probe_sync.json."""
import argparse, json, os, sys, time, traceback
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument('--async-off', action='store_true'); ap.add_argument('--updates', type=int, default=80)
a, _ = ap.parse_known_args()
from isaacsim import SimulationApp
cfg = {'headless': False, 'width': 1280, 'height': 720, 'renderer': 'RaytracedLighting'}
app = SimulationApp(cfg)
R = {'async_off': a.async_off}
try:
    import carb, numpy as np, omni.usd, omni.timeline
    from pxr import UsdGeom, Gf
    if a.async_off:
        s = carb.settings.get_settings()
        for k in ['/app/asyncRendering', '/app/asyncRenderingLowLatency', '/omni/replicator/asyncRendering']:
            s.set(k, False)
        R['settings'] = {k: s.get(k) for k in ['/app/asyncRendering', '/app/asyncRenderingLowLatency', '/omni/replicator/asyncRendering']}
    ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
    import scene
    from d435i_rig import D435iRig, H, W
    stage = omni.usd.get_context().get_stage(); scene.build(stage)
    TABLE = 0.90; HA, HB = TABLE + 0.45, TABLE + 0.75
    down = (1.0, 0.0, 0.0, 0.0)   # w,x,y,z identity: USD camera looks along -Z = straight down
    rig = D435iRig(stage, '/World/sync_rig', (0.30, -0.25, HA), down, fps=60, seed=1)
    op = [o for o in UsdGeom.Xformable(stage.GetPrimAtPath('/World/sync_rig')).GetOrderedXformOps() if o.GetOpType() == UsdGeom.XformOp.TypeTranslate][0]
    tl = omni.timeline.get_timeline_interface(); tl.play()
    for _ in range(30): app.update()
    seq = []; timings = []
    for i in range(a.updates):
        h = HA if i % 2 == 0 else HB
        op.Set(Gf.Vec3d(0.30, -0.25, h)); app.update()
        t = time.perf_counter(); zd, _ = rig.sensors['depth'].get_data('distance_to_image_plane'); t1 = time.perf_counter()
        f = rig.read(); t2 = time.perf_counter()
        if zd is None or f is None: seq.append(None); continue
        z = float(np.array(zd.numpy()).reshape(H, W)[H // 2, W // 2]); seq.append([i, h, round(z, 4)])
        timings.append([t1 - t, t2 - t1])
    # lag k: rendered height == commanded height k updates earlier (pattern alternates, so lag parity is what is identifiable);
    # also check against previously SET pose explicitly
    hits = {k: 0 for k in range(0, 4)}; tot = 0
    hist = {i: h for i, h, _ in [s for s in seq if s]}
    for s in seq:
        if not s: continue
        i, h, z = s; tot += 1
        for k in hits:
            if i - k in hist and abs((hist[i - k] - TABLE) - z) < 0.01: hits[k] += 1
    R.update({'samples': tot, 'match_by_lag_updates': hits, 'first10': [s for s in seq if s][:10],
              'get_data_ms_median': round(1000 * float(np.median([t[0] for t in timings])), 2),
              'rig_read_ms_median': round(1000 * float(np.median([t[1] for t in timings])), 1)})
    # stage timing of one read
    import d435i_rig as DR
    t = time.perf_counter(); zd, _ = rig.sensors['depth'].get_data('distance_to_image_plane'); zr, _ = rig.sensors['right'].get_data('distance_to_image_plane')
    truth = np.array(zd.numpy(), np.float32).reshape(H, W); right = np.array(zr.numpy(), np.float32).reshape(H, W); t1 = time.perf_counter()
    d, _ = rig.model.observe(truth, right); t2 = time.perf_counter()
    DR.align_depth_mm(np.ascontiguousarray(d.astype(np.uint16)), W, H, DR._kd, DR._kc, DR.PROFILE['rgb_to_depth_offset_m']); t3 = time.perf_counter()
    R['stage_ms'] = {'fetch_to_numpy': round(1000 * (t1 - t), 1), 'observation_model': round(1000 * (t2 - t1), 1), 'align': round(1000 * (t3 - t2), 1)}
except Exception:
    R['error'] = traceback.format_exc()[-2500:]
out = json.dumps(R); print('SYNC_RESULT ' + out, flush=True)
try:
    p = Path(__file__).resolve().parents[1] / 'runs'; p.mkdir(exist_ok=True); (p / ('probe_sync_async_off.json' if a.async_off else 'probe_sync.json')).write_text(out)
except Exception: pass
os._exit(0)   # Kit shutdown can hang for many minutes on Windows; nothing to save here
