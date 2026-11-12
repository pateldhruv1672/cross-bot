
import json, sys, traceback
from pathlib import Path
from isaacsim import SimulationApp
app = SimulationApp({'headless': False, 'width': 1600, 'height': 900, 'renderer': 'RaytracedLighting'})
import numpy as np, omni.usd, omni.timeline
ROOT = Path(__file__).resolve().parent; sys.path.insert(0, str(ROOT))
out = ROOT / 'runs' / 'mount_check'; out.mkdir(parents=True, exist_ok=True); rep = {}
try:
    import scene, controller as C
    from pxr import UsdGeom, Gf
    from isaacsim.sensors.experimental.rtx import RtxCamera, CameraSensor
    stage = omni.usd.get_context().get_stage(); arms = scene.build(stage); scene.add_wrist_hardware(stage)
    tl = omni.timeline.get_timeline_interface(); tl.play()
    for _ in range(10): app.update()
    from isaacsim.core.experimental.prims import Articulation, XformPrim
    ctl = {s: C.ArmController(Articulation(p), XformPrim(f'{p}/gripper/xarm_gripper_base_link')) for s, p in arms.items()}
    tgt = {'left': (-0.15, -0.05, 1.10), 'right': (0.15, -0.05, 1.10)}
    for _ in range(300):
        app.update()
        for s in ctl: ctl[s].step(np.array(tgt[s]), C.down_quat(0.0))
    cache = UsdGeom.XformCache()
    for s in arms:
        g = f'/World/{s}/gripper/xarm_gripper_base_link'
        M = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(g))
        body = [p for p in stage.GetPrimAtPath(g).GetChildren() if p.GetName().startswith('d435i_body')][0]
        Mb = cache.GetLocalToWorldTransform(body)
        bw = Mb.ExtractTranslation(); gw = M.ExtractTranslation()
        base = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(f'/World/{s}')).ExtractTranslation()
        rep[s] = {'gripper_world': list(gw), 'camera_body_world': list(bw), 'body_minus_gripper': [round(bw[i]-gw[i],4) for i in range(3)],
                  'arm_base_world': list(base), 'gripper_x_axis_world': [round(v,3) for v in M.TransformDir(Gf.Vec3d(1,0,0))],
                  'gripper_y_axis_world': [round(v,3) for v in M.TransformDir(Gf.Vec3d(0,1,0))]}
    shots = {}
    for name, eye, look in [('front', (0.0, -0.95, 1.45), (0.0, -0.05, 1.18)), ('top', (0.0, -0.05, 2.05), (0.0, -0.05, 1.18))]:
        path = f'/World/check_{name}'
        q = scene.look_quat(np.subtract(look, eye), (0, 0, 1) if name == 'front' else (0, 1, 0))
        cam = RtxCamera(path, translations=np.array([eye]), orientations=np.array([q]))
        uc = UsdGeom.Camera(stage.GetPrimAtPath(path)); uc.GetFocalLengthAttr().Set(18.0); uc.GetHorizontalApertureAttr().Set(20.955); uc.GetVerticalApertureAttr().Set(20.955 * 720 / 1280); uc.GetClippingRangeAttr().Set(Gf.Vec2f(.01, 100.))
        shots[name] = CameraSensor(cam, resolution=(720, 1280), annotators=['rgb'])
    for _ in range(40): app.update()
    from PIL import Image
    for n, sns in shots.items():
        d, _ = sns.get_data('rgb'); Image.fromarray(np.array(d.numpy()[..., :3], dtype=np.uint8)).save(out / f'{n}.png')
except BaseException:
    rep['exception'] = traceback.format_exc()
finally:
    (out / 'report.json').write_text(json.dumps(rep, indent=1)); print('PROBE_DONE', flush=True); app.close()
