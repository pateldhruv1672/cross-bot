import argparse, json, time, sys, traceback
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument('--seconds', type=float, default=25); ap.add_argument('--headless', action='store_true')
a, _ = ap.parse_known_args()
from isaacsim import SimulationApp
app = SimulationApp({'headless': a.headless, 'width': 1600, 'height': 900, 'renderer': 'RaytracedLighting'})
import numpy as np
import omni.usd, omni.timeline
ROOT = Path(__file__).resolve().parent; sys.path.insert(0, str(ROOT))
out = ROOT / 'runs' / 'probe'; out.mkdir(parents=True, exist_ok=True)
report = {}
try:
    import scene
    from d435i_rig import D435iRig
    stage = omni.usd.get_context().get_stage()
    arms = scene.build(stage)
    scene.add_block(stage, '/World/Block', 0.05, (0.0, 0.0, 0.90 + 0.026), (0.85, 0.15, 0.10))
    rigs = {}
    for i, (name, (parent, pos, quat)) in enumerate(scene.camera_poses().items()):
        rigs[name] = D435iRig(stage, f'{parent}/d435i_{name}', pos, quat, fps=15, seed=100 + i)
    try:
        from omni.kit.viewport.utility import get_active_viewport
        from isaacsim.core.utils.viewports import set_camera_view
        set_camera_view(eye=[0.0, -1.9, 1.75], target=[0.0, 0.1, 1.0])
    except Exception as e:
        report['viewport_note'] = str(e)
    stage.Export(str(out / 'scene.usda'))
    from isaacsim.core.experimental.prims import Articulation, XformPrim
    tl = omni.timeline.get_timeline_interface(); tl.play()
    for _ in range(10): app.update()
    art = {}
    for side, path in arms.items():
        try:
            art[side] = Articulation(path)
        except Exception as e:
            report[f'articulation_{side}_error'] = repr(e); art[side] = None
    for side, ar in art.items():
        if ar is None: continue
        report[side] = {'dof_names': list(ar.dof_names), 'num_dofs': ar.num_dofs, 'link_names': list(ar.link_names),
                        'jacobian_shape': list(ar.jacobian_matrix_shape), 'limits_deg': None}
        lo, hi = ar.get_dof_limits()
        report[side]['limits'] = [[round(float(x), 3) for x in np.asarray(lo.numpy()).ravel()], [round(float(x), 3) for x in np.asarray(hi.numpy()).ravel()]]
        home = np.radians(json.loads((ROOT / 'setup.json').read_text())['home_joints_deg'])
        idx = [list(ar.dof_names).index(f'joint{i}') for i in range(1, 8)]
        ar.set_dof_position_targets(home[None, :], dof_indices=idx)
    t0 = time.monotonic(); frames = {}
    while app.is_running() and time.monotonic() - t0 < a.seconds:
        app.update()
        if time.monotonic() - t0 > a.seconds - 6 and not frames:
            ok = {n: r.read() for n, r in rigs.items()}
            if all(v is not None for v in ok.values()): frames = ok
    for side, ar in art.items():
        if ar is None: continue
        q = np.asarray(ar.get_dof_positions().numpy()).ravel()
        report[side]['q_after_home_deg'] = [round(float(np.degrees(x)), 2) for x in q]
        gp = XformPrim(f'/World/{side}/gripper/xarm_gripper_base_link')
        p, o = gp.get_world_poses()
        report[side]['gripper_base_world'] = [np.asarray(p.numpy()).ravel().round(4).tolist(), np.asarray(o.numpy()).ravel().round(4).tolist()]
    from PIL import Image
    for n, f in frames.items():
        np.savez_compressed(out / f'{n}.npz', **{k: v for k, v in f.items() if k != 'diag'})
        Image.fromarray(f['rgb']).save(out / f'{n}_rgb.png')
        d = f['aligned_mm'].astype(np.float32); vis = np.clip((d - 300) / 1700, 0, 1)
        Image.fromarray((np.stack([vis, 1 - abs(vis - .5) * 2, 1 - vis], -1) * 255 * (d > 0)[..., None]).astype(np.uint8)).save(out / f'{n}_depth.png')
        report[f'cam_{n}'] = {'valid_depth': float((f['depth_mm'] > 0).mean()), 'median_mm': float(np.median(f['depth_mm'][f['depth_mm'] > 0])) if (f['depth_mm'] > 0).any() else None}
    report['frames_captured'] = sorted(frames)
except BaseException:
    report['exception'] = traceback.format_exc(); traceback.print_exc()
finally:
    (out / 'report.json').write_text(json.dumps(report, indent=1))
    print('PROBE_DONE', flush=True)
    app.close()
