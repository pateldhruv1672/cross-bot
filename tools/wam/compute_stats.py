"""Normalization statistics from the TRAIN split only, in LiLa-WAM's stats format ({"robotwin2": {action, state}}:
min/max; the upstream VLAWrapper maps [min, max] -> [-1, 1] and leaves constant dims unscaled).
Also records mean/std and 0.5/99.5 percentiles for reference."""
import argparse, glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lila_data import read_state_action

ap = argparse.ArgumentParser(); ap.add_argument("--train-dir", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
files = sorted(glob.glob(os.path.join(a.train_dir, "*", "demo_clean", "data", "*.hdf5")))
S, A = zip(*[read_state_action(p) for p in files]); S = np.concatenate(S); A = np.concatenate(A)
def st(x):
    return {"min": x.min(0).tolist(), "max": x.max(0).tolist(), "mean": x.mean(0).tolist(), "std": x.std(0).tolist(),
            "p005": np.percentile(x, 0.5, 0).tolist(), "p995": np.percentile(x, 99.5, 0).tolist()}
out = {"robotwin2": {"action": st(A), "state": st(S)}, "_source": {"train_dir": a.train_dir, "episodes": len(files), "frames": int(len(S))}}
json.dump(out, open(a.out, "w"), indent=1)
print(json.dumps({"episodes": len(files), "frames": len(S), "action_dim": A.shape[1], "state_dim": S.shape[1],
                  "constant_action_dims": int((A.max(0) - A.min(0) < 1e-6).sum())}))
