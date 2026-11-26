import sys, json, hashlib, importlib.util, numpy as np
ds = sys.argv[1]; cfgp = sys.argv[2]
spec = importlib.util.spec_from_file_location("cfg", cfgp); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data import stats as gst
from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
import gr00t; print("gr00t from", gr00t.__file__)
gst.generate_stats(ds); gst.generate_rel_stats(ds, EmbodimentTag.NEW_EMBODIMENT)
h = {f: hashlib.sha256(open(f"{ds}/meta/{f}", "rb").read()).hexdigest() for f in ("stats.json", "relative_stats.json")}
mc = MODALITY_CONFIGS[EmbodimentTag.NEW_EMBODIMENT.value]
ld = LeRobotEpisodeLoader(ds, mc)
df = ld[0]
vk = [c for c in df.columns if c.startswith("video.")]
st = ld.get_dataset_statistics()
out = {"hashes": h, "episodes": len(ld), "ep0_rows": len(df), "video_cols": vk,
       "frame_shape": [list(np.asarray(df[c].iloc[0]).shape) for c in vk],
       "rel_left_arm_shape": list(np.shape(st["relative_action"]["left_arm"]["max"])),
       "rel_left_arm_absmax": float(np.max(np.abs(np.array(st["relative_action"]["left_arm"]["max"])))),
       "grip_q": [st["action"]["left_gripper"]["q01"], st["action"]["left_gripper"]["q99"]]}
print("PREPCHECK " + json.dumps(out))
