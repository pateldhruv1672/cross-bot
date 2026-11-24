"""Render converted mosaic frames next to the source LeRobot frames (decoded independently through the LeRobot
dataset API) for a visual check."""
import sys, os, h5py, numpy as np, cv2, glob
from lerobot.datasets.lerobot_dataset import LeRobotDataset
src, conv, out = sys.argv[1], sys.argv[2], sys.argv[3]
ds = LeRobotDataset("local/serve100", root=src)
rows = []
for p in sorted(glob.glob(conv + "/*/*/demo_clean/data/*.hdf5"))[:4]:
    with h5py.File(p) as f:
        ep = int(f.attrs["episode_index"]); n = len(f["timestamp"]); k = n // 2
        m = cv2.imdecode(np.frombuffer(f["observation/mosaic3/rgb"][k], np.uint8), cv2.IMREAD_COLOR)  # RGB per convention
        st = np.concatenate([f["endpose/left_endpose"][k], [f["endpose/left_gripper"][k]], f["endpose/right_endpose"][k], [f["endpose/right_gripper"][k]]])
        ac = f["joint_action/vector"][k]
    g = int(ds.meta.episodes[ep]["dataset_from_index"]) + k
    it = ds[g]
    srcm = np.concatenate([cv2.resize((it[f"observation.images.{c}"].permute(1, 2, 0).numpy() * 255).astype(np.uint8), (256, 144)) for c in ("bird_eye", "left_wrist", "right_wrist")], axis=1)
    print(ep, k, "state maxdiff", float(np.abs(st - it["observation.state"].numpy()).max()), "action maxdiff", float(np.abs(ac - it["action"].numpy()).max()),
          "pixel mean abs diff", float(np.abs(m.astype(np.float32) - srcm.astype(np.float32)).mean()))
    lab = np.full((18, 768, 3), 255, np.uint8); cv2.putText(lab, f"ep {ep} frame {k}: top=converted HDF5 mosaic, bottom=LeRobot source", (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    rows += [lab, m, srcm]
cv2.imwrite(out, cv2.cvtColor(np.concatenate(rows), cv2.COLOR_RGB2BGR))
