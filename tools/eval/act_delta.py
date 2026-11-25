"""Delta-state action target for LeRobot ACT (Cross-Bot, Dhruv 2026-11-24 11:09 PT: predict movement from the current
position). Same convention as tools/wam/action_space.py (branch crossbot/wam), target `delta_state`:

    action'[t+k][i] = action[t+k][i] - state[t][delta_state_index[i]]   for arm joints (dims 0-6 and 8-14)
    action'[t+k][i] = action[t+k][i]                                     for the grippers (dims 7 and 15, absolute)

where t is the observation (chunk start) frame and k = 0..chunk-1. The dataset on disk is never changed: training
applies the transform at load time (DeltaLeRobotDataset) and normalizes with delta statistics computed on the training
episodes only (state statistics unchanged). A checkpoint trained this way carries the sidecar file
`crossbot_action_space.json` in its pretrained_model directory; inference (tools/eval/policy_server.py,
tools/eval/northstar/offline_act_check.py) reads it and adds s[t] (the state when the chunk was predicted) back to the
unnormalized prediction. Checkpoints without the sidecar are absolute and are served unchanged."""
import json, os
import numpy as np

SIDECAR = "crossbot_action_space.json"
ARM_DIMS = list(range(0, 7)) + list(range(8, 15))
DELTA_STATE_INDEX = [i if i in ARM_DIMS else -1 for i in range(16)]   # action dim i is relative to state dim i
STAT_KEYS = ("min", "max", "mean", "std", "q01", "q10", "q50", "q90", "q99")


# ------------------------------------------------------------------------------------------------ encode / decode
def _ref(x, state, didx):
    """Reference added/subtracted per action dim: state[..., didx[i]] for delta dims, 0 otherwise; broadcast over the
    chunk axis when x has one more dimension than state. Works for torch tensors and numpy arrays."""
    if hasattr(x, "clone"):
        import torch
        st = torch.as_tensor(state, dtype=x.dtype, device=x.device)
        ref = torch.zeros(st.shape[:-1] + (x.shape[-1],), dtype=x.dtype, device=x.device)
    else:
        st = np.asarray(state, dtype=np.float64); ref = np.zeros(st.shape[:-1] + (np.shape(x)[-1],))
    for i, j in enumerate(didx):
        if j >= 0:
            ref[..., i] = st[..., j]
    return ref.unsqueeze(-2) if hasattr(ref, "unsqueeze") and x.dim() == ref.dim() + 1 else (ref[..., None, :] if np.ndim(x) == np.ndim(ref) + 1 else ref)


def encode(action, state, didx=DELTA_STATE_INDEX):
    """action (..., L, D) or (..., D) absolute, state (..., S) at the chunk start -> delta target."""
    return action - _ref(action, state, didx)


def decode(delta, state, didx=DELTA_STATE_INDEX):
    """Inverse of encode."""
    return delta + _ref(delta, state, didx)


# ------------------------------------------------------------------------------------------------ statistics
def compute_delta_stats(root, episodes, chunk=100, didx=DELTA_STATE_INDEX):
    """Statistics of the delta target over every (t, k) pair the training loader can produce from `episodes`
    (k = 0..chunk-1 with t + k inside the episode; padded steps are masked out of the loss and excluded here)."""
    import glob, pandas as pd
    df = pd.concat([pd.read_parquet(f, columns=["episode_index", "frame_index", "observation.state", "action"])
                    for f in sorted(glob.glob(os.path.join(root, "data", "*", "*.parquet")))])
    df = df[df.episode_index.isin(list(episodes))]
    rows = []
    for e, g in df.groupby("episode_index"):
        g = g.sort_values("frame_index"); S = np.stack(g["observation.state"].values).astype(np.float64)
        A = np.stack(g["action"].values).astype(np.float64); n = len(A)
        for k in range(min(chunk, n)):
            rows.append(encode(A[k:], S[: n - k], didx))       # pairs (t, t+k) for every valid t
    X = np.concatenate(rows, 0)
    st = {"count": np.array([X.shape[0]], dtype=np.int64), "min": X.min(0), "max": X.max(0), "mean": X.mean(0), "std": X.std(0)}
    for q, name in ((0.01, "q01"), (0.10, "q10"), (0.50, "q50"), (0.90, "q90"), (0.99, "q99")):
        st[name] = np.quantile(X, q, axis=0)
    return {k: (v.astype(np.float32) if k != "count" else v) for k, v in st.items()}


def stats_to_json(st):
    return {k: np.asarray(v).tolist() for k, v in st.items()}


def stats_from_json(js):
    return {k: (np.asarray(v, dtype=np.int64) if k == "count" else np.asarray(v, dtype=np.float32)) for k, v in js.items()}


# ------------------------------------------------------------------------------------------------ training dataset
try:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset as _LRD
except Exception:          # inference-only environments
    _LRD = object


class DeltaLeRobotDataset(_LRD):
    """LeRobotDataset whose `action` chunk is returned as the delta-state target (module-level class so DataLoader
    worker processes started with spawn, as on Windows, unpickle the same subclass)."""

    @staticmethod
    def _enc(item):
        item["action"] = encode(item["action"], item["observation.state"])
        return item

    def __getitem__(self, idx):
        out = super().__getitem__(idx)
        return [self._enc(i) for i in out] if isinstance(out, list) else self._enc(out)

    def __getitems__(self, indices):         # torch DataLoader uses this batched path when it exists (LeRobot 0.7 does)
        return [self._enc(i) for i in super().__getitems__(indices)]


def make_delta(dataset, delta_stats):
    """Turn a loaded LeRobotDataset into the delta variant in place and replace its action statistics."""
    dataset.__class__ = DeltaLeRobotDataset
    ref = dataset.meta.stats["action"]["mean"]
    conv = (lambda v: __import__("torch").as_tensor(v)) if hasattr(ref, "dim") else (lambda v: np.asarray(v))
    dataset.meta.stats["action"] = {k: conv(v) for k, v in delta_stats.items()}
    return dataset


# ------------------------------------------------------------------------------------------------ sidecar and inference decode
def write_sidecar(pretrained_dir, info):
    os.makedirs(pretrained_dir, exist_ok=True)
    with open(os.path.join(pretrained_dir, SIDECAR), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1)


def read_sidecar(pretrained_dir):
    p = os.path.join(pretrained_dir, SIDECAR)
    if not os.path.exists(p):
        return {"target": "absolute"}
    return json.load(open(p, encoding="utf-8"))


def _queue(policy):
    # The policy's pending-action queue: ACT keeps policy._action_queue, SmolVLA/pi0 keep policy._queues['action'].
    q = getattr(policy, "_action_queue", None)
    if q is None:
        qs = getattr(policy, "_queues", None)
        q = qs.get("action") if isinstance(qs, dict) else None
    return q


class ChunkDecoder:
    """Adds the chunk-start state back for delta_state checkpoints served through policy.select_action().
    Call before(policy, state) right before select_action and after(action) on the unnormalized output."""

    def __init__(self, info, policy):
        self.info = info; self.delta = info.get("target") == "delta_state"
        self.didx = list(info.get("delta_state_index", DELTA_STATE_INDEX)); self.anchor = None
        if self.delta:
            cfg = getattr(policy, "config", None)
            if _queue(policy) is None or getattr(cfg, "temporal_ensemble_coeff", None) is not None:
                raise RuntimeError("delta_state decoding needs an action-chunk queue (ACT _action_queue or SmolVLA/pi0 _queues['action']), no temporal ensembling")

    def reset(self):
        self.anchor = None

    def before(self, policy, state):
        if self.delta and len(_queue(policy)) == 0:      # select_action will predict a new chunk from this state
            self.anchor = np.asarray(state, dtype=np.float64).copy()

    def after(self, action):
        if not self.delta:
            return action
        a = np.asarray(action, dtype=np.float64).copy()
        return decode(a, self.anchor, self.didx)
