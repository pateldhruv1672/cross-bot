"""Normalization statistics from the TRAIN split only.

v1 output (default, unchanged): LiLa-WAM's format {"robotwin2": {action, state}} with min/max (+ mean/std/p005/p995).
--v2: one file with every option tools/wam/action_space.py supports:
  "action" / "state": absolute per-frame stats; "action_delta_state": stats of the delta_state training targets, i.e.
  a[min(t+k, T-1)][i] - s[t][delta_state_index[i]] over every anchor t and chunk step k < chunk (dims with index -1 stay
  absolute), exactly the values the model is trained on. Each block: min, max, mean, std, p01, p99, p005, p995.
  "robotwin2" is also written (absolute min/max) so upstream tools still read the file."""
import argparse, glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lila_data import read_state_action


def st(x):
    return {"min": x.min(0).tolist(), "max": x.max(0).tolist(), "mean": x.mean(0).tolist(), "std": x.std(0).tolist(),
            "p01": np.percentile(x, 1, 0).tolist(), "p99": np.percentile(x, 99, 0).tolist(),
            "p005": np.percentile(x, 0.5, 0).tolist(), "p995": np.percentile(x, 99.5, 0).tolist()}


def delta_targets(S, A, didx, L):
    T = len(A); k = np.arange(L)
    idx = np.minimum(np.arange(T)[:, None] + k[None], T - 1)          # (T, L) target frame per anchor and chunk step
    X = A[idx].astype(np.float64)                                      # (T, L, D)
    for i, j in enumerate(didx):
        if j >= 0:
            X[:, :, i] -= S[:, j][:, None]
    return X.reshape(-1, A.shape[1])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--train-dir", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--v2", action="store_true"); ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--delta-state-index", default="", help="comma list, one per action dim, -1 = absolute")
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.train_dir, "*", "demo_clean", "data", "*.hdf5")))
    SA = [read_state_action(p) for p in files]
    S = np.concatenate([s for s, _ in SA]); A = np.concatenate([x for _, x in SA])
    out = {"robotwin2": {"action": st(A), "state": st(S)}, "_source": {"train_dir": a.train_dir, "episodes": len(files), "frames": int(len(S))}}
    if a.v2:
        didx = [int(x) for x in a.delta_state_index.split(",")]
        assert len(didx) == A.shape[1] and a.chunk > 0
        out.update(action=st(A), state=st(S), chunk=a.chunk, delta_state_index=didx,
                   action_delta_state=st(np.concatenate([delta_targets(s, x, didx, a.chunk) for s, x in SA])))
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({"episodes": len(files), "frames": len(S), "action_dim": A.shape[1], "state_dim": S.shape[1], "v2": a.v2,
                      "constant_action_dims": int((A.max(0) - A.min(0) < 1e-6).sum())}))
