"""Normalization statistics for the pi0.5 run, in the RLC NormStats format (b1k.shared.normalize), from the
TRAIN episodes of the split only. Same definitions as RLC scripts/compute_norm_stats.py:
  state:   global mean/std/q01/q99 over all training frames.
  actions: DELTA actions (arm joints minus the anchor state, grippers absolute) over every anchor x chunk position:
           global mean/std/q01/q99 (the q01/q99 also normalize FAST tokens), per-timestamp mean/std/q01/q99 of shape
           (30, 16) (per-chunk-position normalization), and the Cholesky factor of the (30*32 x 30*32) correlation of
           the z-scored, zero-padded chunks (correlated flow-matching noise; constant / padded dims set to identity,
           +1e-6 I). Spatial (dim x dim) and temporal (step x step) averages are stored for inspection.
Differences: RLC samples chunk windows fully inside the episode; we use every anchor with end-of-episode repetition,
matching the training samples. Correlation uses all chunks up to 2M (RLC's cap).

    python tools/pi05/compute_norm_stats.py --cache <cache> --split-file <split_train44.json> --out <assets>/<asset_id>"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from crossbot_pi05 import ACTION_HORIZON, DELTA_MASK, MODEL_ACTION_DIM, install_rlc
from crossbot_pi05.data import EpisodeCache, delta_chunks


def correlation_cholesky(chunks, target_dim, max_samples=2_000_000, seed=42):
    N, H, D = chunks.shape
    if D < target_dim:
        chunks = np.concatenate([chunks, np.zeros((N, H, target_dim - D))], axis=2)
    flat = chunks.reshape(N, H * target_dim)
    if N > max_samples:
        flat = flat[np.random.RandomState(seed).choice(N, max_samples, replace=False)]
    mu, sd = flat.mean(0), flat.std(0); const = sd < 1e-6
    z = np.zeros_like(flat); z[:, ~const] = (flat[:, ~const] - mu[~const]) / sd[~const]
    C = np.cov(z, rowvar=False)
    d = np.diag(C).copy(); cm = d < 1e-10; d[cm] = 1.0
    C = C / np.sqrt(d[:, None] * d[None, :]); C[cm, :] = 0; C[:, cm] = 0; np.fill_diagonal(C, 1.0)
    eps = 1e-6; Creg = C + eps * np.eye(len(C)); mn = np.linalg.eigvalsh(Creg).min()
    if mn <= 0:
        eps = max(1e-5, -mn + 1e-5); Creg = C + eps * np.eye(len(C))
    L = np.linalg.cholesky(Creg)
    C4 = C.reshape(H, target_dim, H, target_dim)
    spatial = np.mean([C4[t, :, t, :] for t in range(H)], axis=0)
    temporal = np.mean([C4[:, d, :, d] for d in range(D)], axis=0)
    return L, spatial, temporal, {"constant_dims": int(const.sum()), "epsilon": eps, "min_eig": float(mn), "samples": int(len(flat))}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cache", required=True); ap.add_argument("--split-file", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--rlc-root", default=None)
    a = ap.parse_args()
    install_rlc(a.rlc_root)
    from b1k.shared import normalize as _normalize
    sp = json.load(open(a.split_file))
    cache = EpisodeCache(a.cache, "train", sp["train_all"])
    S = np.concatenate([e["state"] for e in cache.eps]).astype(np.float64)
    ch = delta_chunks(cache, DELTA_MASK)                                   # (N, 30, 16)
    flat = ch.reshape(-1, ch.shape[-1])
    L, spatial, temporal, info = correlation_cholesky(ch, MODEL_ACTION_DIM)
    stats = {
        "state": _normalize.NormStats(mean=S.mean(0), std=S.std(0), q01=np.percentile(S, 1, 0), q99=np.percentile(S, 99, 0)),
        "actions": _normalize.NormStats(
            mean=flat.mean(0), std=flat.std(0), q01=np.percentile(flat, 1, 0), q99=np.percentile(flat, 99, 0),
            per_timestamp_mean=ch.mean(0), per_timestamp_std=ch.std(0),
            per_timestamp_q01=np.percentile(ch, 1, 0), per_timestamp_q99=np.percentile(ch, 99, 0),
            action_correlation_cholesky=L, action_correlation_spatial=spatial, action_correlation_temporal=temporal),
    }
    os.makedirs(a.out, exist_ok=True)
    _normalize.save(a.out, stats)
    meta = {"split_file": os.path.abspath(a.split_file), "train_episodes": len(cache.eps), "frames": int(len(S)), "chunks": int(len(ch)),
            "action_horizon": ACTION_HORIZON, "delta_mask": list(DELTA_MASK), "correlation": info,
            "per_timestamp_std_min": float(ch.std(0)[:, [i for i, m in enumerate(DELTA_MASK) if m]].min())}
    json.dump(meta, open(os.path.join(a.out, "norm_stats_meta.json"), "w"), indent=1)
    print("NORM_STATS_DONE " + json.dumps(meta))


if __name__ == "__main__":
    main()
