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


# ------------------------------------------------------------------------------------------------ data fix (2026-11-25)
# The planner records the same physical arm pose with joints a full turn (2*pi) apart, so the policy sees joint values at
# test time that it never saw with that image. Fix without new demonstrations:
#   * state canonicalisation: every arm joint is mapped into one 2*pi window whose cut lies in the largest gap of the
#     training values (c + wrap(q - c)); the action target stays the raw motion a - s (branch independent) and inference
#     adds it to the RAW simulator state, so the commanded joint path is unchanged;
#   * state noise: training perturbs the observed state and computes the target relative to the perturbed state, so the
#     policy learns to move back toward the demonstration (DART-like, state only);
#   * end-of-episode oversampling: the last T frames of every training episode are drawn R extra times per epoch, so
#     "hold still at the end of the skill" is learned (the harness ends a skill only after the arm stops).
TWO_PI = 2.0 * np.pi


def canon_state(state, centers):
    """Copy of state with state[..., d] mapped into [c - pi, c + pi) for every (d, c) in centers (torch or numpy)."""
    if hasattr(state, "clone"):
        out = state.clone()
        for d, c in centers.items():
            v = out[..., int(d)] - c
            out[..., int(d)] = c + v - TWO_PI * ((v + np.pi) / TWO_PI).floor()
        return out
    out = np.array(state, dtype=np.float64, copy=True)
    for d, c in centers.items():
        v = out[..., int(d)] - c
        out[..., int(d)] = c + v - TWO_PI * np.floor((v + np.pi) / TWO_PI)
    return out


def gap_centers(S, dims=ARM_DIMS):
    """Per joint: the window centre opposite the middle of the largest empty arc of the training values.
    Returns ({dim: centre}, {dim: largest gap in rad})."""
    cen, gap = {}, {}
    for d in dims:
        a = np.sort(np.mod(np.asarray(S)[:, d], TWO_PI)); g = np.diff(np.concatenate([a, a[:1] + TWO_PI])); i = int(np.argmax(g))
        cut = a[i] + g[i] / 2.0
        cen[int(d)] = float(np.mod(cut + np.pi + np.pi, TWO_PI) - np.pi); gap[int(d)] = float(g[i])
    return cen, gap


class FixLeRobotDataset(DeltaLeRobotDataset):
    """Delta target + canonical state + optional state noise (settings in self._crossbot_fix)."""

    def _fix(self, item):
        F = self._crossbot_fix; s = item["observation.state"]
        if F.get("state_noise"):
            import torch
            n = torch.zeros_like(s); n[..., ARM_DIMS] = torch.randn_like(n[..., ARM_DIMS]) * float(F["state_noise"]); s = s + n
        item["action"] = encode(item["action"], s)
        item["observation.state"] = idle_mask(canon_state(s, F["centers"]), F.get("idle"), item.get("task"))
        return item

    def __getitem__(self, idx):
        out = _LRD.__getitem__(self, idx)
        return [self._fix(i) for i in out] if isinstance(out, list) else self._fix(out)

    def __getitems__(self, indices):
        return [self._fix(i) for i in _LRD.__getitems__(self, indices)]


def idle_mask(state, idle, task):
    """Replace the idle arm's state (arm not used by this skill) with a constant, so the policy conditions only on the acting
    arm: idle = {task string: {"dims": [...], "value": [...]}}. Unknown task or no idle map: unchanged."""
    if not idle or task not in idle:
        return state
    m = idle[task]; out = state.clone() if hasattr(state, "clone") else np.array(state, dtype=np.float64, copy=True)
    for d, v in zip(m["dims"], m["value"]):
        out[..., int(d)] = v
    return out


def make_fix(dataset, centers, state_stats=None, state_noise=0.0, idle=None):
    """Turn a delta dataset (make_delta) into the fixed variant in place; replaces the state statistics with those of the
    canonical states (centers keys may be str from JSON)."""
    dataset.__class__ = FixLeRobotDataset
    dataset._crossbot_fix = {"centers": {int(k): float(v) for k, v in centers.items()}, "state_noise": float(state_noise), "idle": idle}
    if state_stats is not None:
        ref = dataset.meta.stats["observation.state"]["mean"]
        conv = (lambda v: __import__("torch").as_tensor(v)) if hasattr(ref, "dim") else (lambda v: np.asarray(v))
        dataset.meta.stats["observation.state"] = {k: conv(v) for k, v in state_stats.items()}
    return dataset


def tail_sampler_class(base, tail_frames, tail_repeat):
    """Subclass of LeRobot's EpisodeAwareSampler that appends the last `tail_frames` frames of every used episode
    `tail_repeat` extra times (training sampler only: shuffle=True)."""

    class TailSampler(base):
        def __init__(self, dataset_from_indices, dataset_to_indices, episode_indices_to_use=None, drop_n_first_frames=0,
                     drop_n_last_frames=0, shuffle=False, seed=0, absolute_to_relative_idx=None):
            super().__init__(dataset_from_indices, dataset_to_indices, episode_indices_to_use, drop_n_first_frames,
                             drop_n_last_frames, shuffle, seed, absolute_to_relative_idx)
            self._tail = np.zeros(0, dtype=np.int64); self._base_n = self._num_frames
            if shuffle and tail_frames > 0 and tail_repeat > 0:
                fr = np.asarray(dataset_from_indices, dtype=np.int64); to = np.asarray(dataset_to_indices, dtype=np.int64) - drop_n_last_frames
                use = range(len(fr)) if episode_indices_to_use is None else [int(e) for e in episode_indices_to_use]
                t = [np.arange(max(fr[e], to[e] - tail_frames), to[e]) for e in use if to[e] > fr[e]]
                self._tail = np.tile(np.concatenate(t), tail_repeat) if t else self._tail
                self._num_frames = self._base_n + len(self._tail)

        def _frame_index(self, position):
            if position < self._base_n:
                return super()._frame_index(position)
            a = int(self._tail[position - self._base_n])
            return self._absolute_to_relative[a] if self._absolute_to_relative is not None else a

    return TailSampler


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

    def model_state(self, state, task=None):
        """State as the model saw it in training (canonicalised arm joints and masked idle arm when the checkpoint was
        trained with the data fix); the anchor for decoding stays the raw state."""
        sc = self.info.get("state_canon") or {}
        if not sc.get("centers"):
            return state
        s = canon_state(np.asarray(state, dtype=np.float64), {int(k): v for k, v in sc["centers"].items()})
        return idle_mask(s, sc.get("idle_mask"), task)

    def before(self, policy, state):
        if self.delta and len(_queue(policy)) == 0:      # select_action will predict a new chunk from this state
            self.anchor = np.asarray(state, dtype=np.float64).copy()

    def after(self, action):
        if not self.delta:
            return action
        a = np.asarray(action, dtype=np.float64).copy()
        return decode(a, self.anchor, self.didx)
