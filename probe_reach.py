import argparse, json, time, sys, traceback
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument('--headless', action='store_true'); a, _ = ap.parse_known_args()
from isaacsim import SimulationApp
app = SimulationApp({'headless': a.headless, 'width': 1600, 'height': 900, 'renderer': 'RaytracedLighting'})
import numpy as np, omni.usd, omni.timeline
ROOT = Path(__file__).resolve().parent; sys.path.insert(0, str(ROOT))
out = ROOT / 'runs' / 'reach'; out.mkdir(parents=True, exist_ok=True); report = {}
try:
    import scene, controller as C
    from d435i_rig import D435iRig
    stage = omni.usd.get_context().get_stage(); arms = scene.build(stage); scene.add_wrist_hardware(stage)
    scene.add_block(stage, '/World/Block', 0.05, (0.0, 0.0, 0.926), (0.85, 0.15, 0.10))
    rigs = {n: D435iRig(stage, f'{p}/d435i_{n}', pos, q, fps=15, seed=100 + i) for i, (n, (p, pos, q)) in enumerate(scene.camera_poses().items())}
    from isaacsim.core.utils.viewports import set_camera_view
    set_camera_view(eye=[0.0, -1.9, 1.75], target=[0.0, 0.1, 1.0])
    from isaacsim.core.experimental.prims import Articulation, XformPrim
    tl = omni.timeline.get_timeline_interface(); tl.play()
    for _ in range(10): app.update()
    ctl = {s: C.ArmController(Articulation(p), XformPrim(f'{p}/gripper/xarm_gripper_base_link')) for s, p in arms.items()}
    top = 0.90
    targets = {'left': [(-0.15, -0.05, top + 0.20), (-0.05, 0.05, top + 0.08), (-0.25, 0.10, top + 0.12), (0.0, -0.15, top + 0.25)],
               'right': [(0.15, -0.05, top + 0.20), (0.05, 0.05, top + 0.08), (0.25, 0.10, top + 0.12), (0.0, 0.15, top + 0.25)]}
    yaw = {'left': 0.0, 'right': 0.0}
    res = {s: [] for s in ctl}; t0 = time.monotonic(); n_updates = 0
    for k in range(4):
        grip = C.GRIPPER_OPEN if k % 2 == 0 else C.GRIPPER_CLOSED
        for s in ctl: ctl[s].grip_cmd = grip
        for it in range(240):
            app.update(); n_updates += 1
            errs = {s: ctl[s].step(np.array(targets[s][k]), C.down_quat(yaw[s]))[1:] for s in ctl}
        for s in ctl:
            q = ctl[s].q()
            res[s].append({'target': targets[s][k], 'pos_err_mm': round(1000 * errs[s][0], 2), 'rot_err_deg': round(float(np.degrees(errs[s][1])), 2),
                           'grip_cmd': grip, 'drive_joint': round(float(q[ctl[s].grip_idx[0]]), 3), 'q_deg': np.degrees(q[ctl[s].arm_idx]).round(1).tolist()})
        if k == 0:
            fr = {n: r.read() for n, r in rigs.items()}
            from PIL import Image
            for n, f in fr.items():
                if f is None: continue
                Image.fromarray(f['rgb']).save(out / f'{n}_rgb.png')
                d = f['aligned_mm'].astype(np.float32); vis = np.clip((d - 150) / 1200, 0, 1)
                Image.fromarray((np.stack([vis, 1 - abs(vis - .5) * 2, 1 - vis], -1) * 255 * (d > 0)[..., None]).astype(np.uint8)).save(out / f'{n}_depth.png')
                report[f'cam_{n}_valid'] = float((f['depth_mm'] > 0).mean())
    report['reach'] = res; report['updates_per_s'] = round(n_updates / (time.monotonic() - t0), 2)
except BaseException:
    report['exception'] = traceback.format_exc(); traceback.print_exc()
finally:
    (out / 'report.json').write_text(json.dumps(report, indent=1)); print('PROBE_DONE', flush=True); app.close()
