"""D435i-style camera rig: depth (left imager) origin, colour +15 mm, right imager +50 mm along optical X.
All three are USD cameras looking down their local -Z; the rig Xform is placed on a robot link or in the world.
The observation model is the same documentation-informed surrogate used in isaac-sim-depth-camera-d435i."""
import json
from pathlib import Path
import numpy as np
from pxr import UsdGeom, Gf
from isaacsim.sensors.experimental.rtx import RtxCamera, CameraSensor
from d435i_model import DepthObservationModel, intrinsics

ROOT = Path(__file__).resolve().parent
PROFILE = json.loads((ROOT / 'd435i_profile.json').read_text())
W, H = PROFILE['width'], PROFILE['height']
K = intrinsics(PROFILE)
from alignment import align_depth_mm, BACKEND as ALIGN_BACKEND
_kd = np.array([K['depth'][k] for k in ['fx', 'fy', 'cx', 'cy']], dtype=np.float32)
_kc = np.array([K['color'][k] for k in ['fx', 'fy', 'cx', 'cy']], dtype=np.float32)


class D435iRig:
    def __init__(self, stage, path, translation, orientation_wxyz, fps, seed, color_depth=True):
        """color_depth=False omits the colour sensor's distance_to_image_plane annotator: fetch()/process() never read
        it (depth comes from the depth and right imagers), so the recorded rgb/depth_mm/aligned_mm are unchanged."""
        self.path = path
        xf = UsdGeom.Xform.Define(stage, path)
        api = UsdGeom.XformCommonAPI(xf)
        api.SetTranslate(Gf.Vec3d(*map(float, translation)))
        w, x, y, z = map(float, orientation_wxyz)
        xf.ClearXformOpOrder()
        xf.AddTranslateOp().Set(Gf.Vec3d(*map(float, translation)))
        xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(w, x, y, z))
        self.sensors = {}
        for name, intr, dx in [('color', K['color'], PROFILE['rgb_to_depth_offset_m']), ('depth', K['depth'], 0.0),
                               ('right', K['depth'], PROFILE['stereo_baseline_m'])]:
            cam = RtxCamera(f'{path}/{name}', tick_rate=fps, translations=np.array([dx, 0., 0.]), orientations=np.array([1., 0., 0., 0.]))
            usd = UsdGeom.Camera(stage.GetPrimAtPath(f'{path}/{name}'))
            # focal length and apertures in the SAME USD units (the experimental setter converts units)
            usd.GetFocalLengthAttr().Set(10.)
            usd.GetHorizontalApertureAttr().Set(10. * W / intr['fx'])
            usd.GetVerticalApertureAttr().Set(10. * H / intr['fy'])
            usd.GetClippingRangeAttr().Set(Gf.Vec2f(.01, 100.))
            ann = (['rgb', 'distance_to_image_plane'] if color_depth else ['rgb']) if name == 'color' else ['distance_to_image_plane']
            self.sensors[name] = CameraSensor(cam, resolution=(H, W), annotators=ann)
        self.model = DepthObservationModel(PROFILE, seed=seed) if 'seed' in DepthObservationModel.__init__.__code__.co_varnames else DepthObservationModel(PROFILE)

    def fetch(self):
        """Fast (a few ms): copy the rendered RGB and the two clean depth images out of the sensors. None if not ready."""
        rg, _ = self.sensors['color'].get_data('rgb')
        zd, _ = self.sensors['depth'].get_data('distance_to_image_plane')
        zr, _ = self.sensors['right'].get_data('distance_to_image_plane')
        if rg is None or zd is None or zr is None:
            return None
        rgb = np.ascontiguousarray(np.array(rg.numpy()[..., :3], dtype=np.uint8))
        if rgb.shape != (H, W, 3):
            return None
        return {'rgb': rgb, 'truth': np.array(zd.numpy(), dtype=np.float32).reshape(H, W), 'right': np.array(zr.numpy(), dtype=np.float32).reshape(H, W)}

    def read(self, mode='documented'):
        """Returns dict with rgb (H,W,3 uint8), depth_mm (observation, depth frame), aligned_mm (colour frame), truth_m (clean, depth frame), or None if not ready."""
        raw = self.fetch()
        return None if raw is None else self.process(raw, mode)

    def process(self, raw, mode='documented'):
        """Slow part (D435i observation model + alignment): safe to run off the render thread on fetched arrays."""
        rgb, truth, right = raw['rgb'], raw['truth'], raw['right']
        depth, diag = self.model.observe(truth, right, mode=mode)
        depth = np.ascontiguousarray(depth.astype(np.uint16))
        aligned = align_depth_mm(depth, W, H, _kd, _kc, PROFILE['rgb_to_depth_offset_m'])
        return {'rgb': rgb, 'depth_mm': depth, 'aligned_mm': aligned,
                'truth_m': np.where(np.isfinite(truth), truth, 0).astype(np.float32), 'diag': diag}
