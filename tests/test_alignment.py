import sys, json, time, numpy as np
sys.path.insert(0, '.')
import alignment as A
from d435i_model import intrinsics
P = json.load(open('d435i_profile.json')); K = intrinsics(P); W, H = P['width'], P['height']
kd = np.array([K['depth'][k] for k in ['fx','fy','cx','cy']], np.float32); kc = np.array([K['color'][k] for k in ['fx','fy','cx','cy']], np.float32)
rng = np.random.default_rng(0); worst = 0; n = 0
for trial in range(12):
    z = rng.uniform(150, 3000, (H, W)).astype(np.uint16)
    if trial % 3 == 0: z[:, : W // 3] = 180               # very near band: wide footprints
    if trial % 3 == 1: z[rng.random((H, W)) < 0.4] = 0     # holes
    if trial % 3 == 2: z = np.full((H, W), 400 + 300 * trial, np.uint16); z[::7] = 0
    a = A.align_depth_mm(z, W, H, kd, kc, P['rgb_to_depth_offset_m']); t = time.time()
    b = A.align_numpy(z, W, H, kd, kc, P['rgb_to_depth_offset_m']); dt = time.time() - t
    diff = int((a != b).sum()); worst = max(worst, diff); n += 1
print(json.dumps({'backend': A.BACKEND, 'trials': n, 'max_mismatched_pixels': worst, 'numpy_seconds_last': round(dt, 3), 'shape': [H, W]}))
