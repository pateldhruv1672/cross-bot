"""Training data for pi0.5 from the precomputed frame cache (tools/pi05/precompute_frames.py).

Cache layout, one directory per episode: <cache>/<split>/ep_XXXX/{bird_eye,left_wrist,right_wrist}.npy (T,224,224,3) uint8
(openpi resize_with_pad of the raw 480x848 frames), lowdim.npz (state (T,16), action (T,16), task_index, episode_index).
Every frame is an anchor. The action chunk is a[t .. t+29]; past the episode end the last action is repeated (the
robot holds its final target), which is also what the norm statistics use. Samples are returned as raw dicts in the
format the RLC transforms expect after their repack step (image / image_mask / state / actions / task_index /
subtask_state), so the upstream DeltaActions, per-timestamp Normalize, TaskIndexToTaskId, PadStatesAndActions and
TokenizeFASTActions run unchanged."""
import glob, json, os
import numpy as np
from . import ACTION_HORIZON, CAMERAS, NUM_STAGES, stage_of


class EpisodeCache:
    def __init__(self, root, split, episodes=None):
        dirs = sorted(glob.glob(os.path.join(root, split, "ep_*")))
        if episodes is not None:
            keep = {int(e) for e in episodes}
            dirs = [d for d in dirs if int(os.path.basename(d)[3:]) in keep]
            missing = keep - {int(os.path.basename(d)[3:]) for d in dirs}
            assert not missing, f"episodes missing from cache {root}/{split}: {sorted(missing)[:10]}"
        self.eps = []
        for d in dirs:
            z = np.load(os.path.join(d, "lowdim.npz"))
            self.eps.append({"dir": d, "state": z["state"].astype(np.float32), "action": z["action"].astype(np.float32),
                             "task_index": int(z["task_index"]), "episode_index": int(z["episode_index"]), "T": len(z["state"])})
        self.index = np.array([(i, t) for i, e in enumerate(self.eps) for t in range(e["T"])], dtype=np.int64)
        self._mm = {}

    def images(self, i):
        if i not in self._mm:   # lazily memory-map per worker process
            self._mm[i] = {cam: np.load(os.path.join(self.eps[i]["dir"], f"{cam}.npy"), mmap_mode="r") for cam, _ in CAMERAS}
        return self._mm[i]

    def chunk(self, i, t):
        a = self.eps[i]["action"]; idx = np.minimum(np.arange(t, t + ACTION_HORIZON), len(a) - 1)
        return a[idx]


class CrossbotPi05Dataset:
    """torch-style map dataset (len / getitem) of raw samples."""

    def __init__(self, root, split, episodes=None):
        self.cache = EpisodeCache(root, split, episodes)

    def __len__(self):
        return len(self.cache.index)

    def __getitem__(self, k):
        i, t = (int(x) for x in self.cache.index[int(k)])
        e = self.cache.eps[i]; mm = self.cache.images(i)
        return {
            "image": {key: np.ascontiguousarray(mm[cam][t]) for cam, key in CAMERAS},
            "image_mask": {key: np.True_ for _, key in CAMERAS},
            "state": e["state"][t].copy(),
            "actions": self.cache.chunk(i, t).copy(),
            "task_index": np.int32(e["task_index"]),
            "subtask_state": np.int32(stage_of(t, e["T"], e["task_index"])),
            "episode_index": np.int32(e["episode_index"]), "frame_index": np.int32(t),
        }


def delta_chunks(cache, mask):
    """all training chunks as delta actions relative to the anchor state (for norm stats / FAST), (N, H, 16) float64"""
    m = np.asarray(mask, bool); out = []
    for i, e in enumerate(cache.eps):
        T = e["T"]; idx = np.minimum(np.arange(T)[:, None] + np.arange(ACTION_HORIZON)[None], T - 1)
        c = e["action"][idx].astype(np.float64)
        c[:, :, m] -= e["state"][:, None, m]
        out.append(c)
    return np.concatenate(out)
