"""Cross-Bot dataset adapter for LiLa-WAM (upstream: github.com/teee000/LiLa-WAM, pinned commit in tools/wam/README.md).

Subclasses the upstream RobotWinTaskDataset (HDF5 task layout, flow-matching action chunks, future-frame target) and adds:
  * state from `state/vector` when present (G1, 51-D); otherwise the upstream endpose/* concatenation (xArm, 16-D joints)
  * `anchor_valid` (G1 stale-render frames are kept in the sequence but never used as anchors)
  * optional episode cap for smoke runs
Everything else (chunk/mask construction, image normalization, future frame, task-condition vectors) is upstream code."""
import os, sys
import numpy as np, h5py, torch, cv2

LILA_ROOT = os.environ.get("LILA_WAM_ROOT", os.path.expanduser("~/Dhruv/wam/LiLa-WAM"))
if LILA_ROOT not in sys.path:
    sys.path.insert(0, LILA_ROOT)
from dataloader.dataset import RobotWinTaskDataset, _decode, collate_fn  # noqa: E402,F401


class CrossBotLilaDataset(RobotWinTaskDataset):
    def __init__(self, *a, max_episodes=0, **kw):
        self._max_episodes = int(max_episodes or 0)
        super().__init__(*a, **kw)

    def _load_episodes(self):
        super()._load_episodes()
        self.all_episodes.sort(key=lambda e: (e["task_name"], e["hdf5_path"]))
        if self._max_episodes:
            # keep the first N per task so every task stays represented
            per = {}
            for e in self.all_episodes:
                per.setdefault(e["task_name"], []).append(e)
            self.all_episodes = [e for v in per.values() for e in v[: self._max_episodes]]

    def _build_index_map(self):
        super()._build_index_map()
        keep = []
        for ep in self.episode_metadata:
            with h5py.File(ep["hdf5_path"], "r") as f:
                v = f["anchor_valid"][:].astype(bool) if "anchor_valid" in f else np.ones(ep["length"], bool)
            keep.append(np.arange(ep["global_start"], ep["global_end"])[v])
        n0 = len(self.valid_indices)
        self.valid_indices = np.concatenate(keep)
        self.n_invalid_anchors = n0 - len(self.valid_indices)

    def _load_hdf5_data(self, hdf5_path, query_indices):
        with h5py.File(hdf5_path, "r") as root:
            has_vec = "state" in root and "vector" in root["state"]
        if not has_vec:
            return super()._load_hdf5_data(hdf5_path, query_indices)
        # same as upstream, but state from state/vector
        out = {}
        with h5py.File(hdf5_path, "r") as root:
            def take(ds, idx):
                idx = np.asarray(idx); u = np.unique(idx)
                return ds[u][np.searchsorted(u, idx)]
            out["action_sequence"] = torch.from_numpy(take(root["joint_action"]["vector"], query_indices["action"])).float()
            out["state"] = torch.from_numpy(take(root["state"]["vector"], query_indices["state"])).float()
            out["frame"] = {}
            for cam in self.camera_names:
                imgs = np.stack([_decode(b) for b in take(root["observation"][cam]["rgb"], query_indices[cam])])
                if (imgs.shape[2], imgs.shape[1]) != self.image_size:
                    imgs = np.stack([cv2.resize(i, self.image_size, interpolation=cv2.INTER_LINEAR) for i in imgs])
                out["frame"][cam] = np.ascontiguousarray(imgs)
            if self.use_future_feat and "future_frame" in query_indices:
                cam0 = self.camera_names[0]
                fut = np.stack([_decode(b) for b in take(root["observation"][cam0]["rgb"], query_indices["future_frame"])])
                if (fut.shape[2], fut.shape[1]) != self.image_size:
                    fut = np.stack([cv2.resize(i, self.image_size, interpolation=cv2.INTER_LINEAR) for i in fut])
                out["future_frame"] = fut
        return out


def make_dataset(cfg, split_dir, val=False, max_episodes=0):
    from omegaconf import OmegaConf
    ff = cfg.model.get("future_feat", {})
    return CrossBotLilaDataset(
        dataset_dir=split_dir, data_mode=cfg.dataset.data_mode,
        indices_config=OmegaConf.to_container(cfg.dataset.indices_config, resolve=True),
        camera_names=list(cfg.dataset.camera_names), image_size=tuple(cfg.dataset.image_size), val=val,
        image_aug=bool(cfg.dataset.image_aug) and not val,
        task_cond_dir=cfg.dataset.task_cond_dir if cfg.model.get("use_task_cond", False) else None,
        use_future_feat=bool(ff.get("enabled", False)) if ff else False,
        future_frame_offset=cfg.dataset.get("future_frame_offset", None), max_episodes=max_episodes)


def read_state_action(path):
    with h5py.File(path, "r") as f:
        a = f["joint_action/vector"][:]
        if "state" in f and "vector" in f["state"]:
            s = f["state/vector"][:]
        else:
            g = lambda k: f["endpose"][k][:]
            lg, rg = g("left_gripper"), g("right_gripper")
            s = np.concatenate([g("left_endpose"), lg[:, None] if lg.ndim == 1 else lg, g("right_endpose"), rg[:, None] if rg.ndim == 1 else rg], 1)
    return s.astype(np.float64), a.astype(np.float64)


class CachedFeatureDataset(CrossBotLilaDataset):
    """Reads precomputed frozen-DINOv3 features (tools/wam/precompute_dino_features.py) instead of images.
    Returns dino_cached (n_layers, N, hidden) and future_cached (patches, hidden) as int16 (raw bf16 bits)."""
    def __init__(self, *a, feature_dir, feat_layers, future_target_layer, num_register_tokens=4, **kw):
        self.feature_dir = feature_dir
        self.li_future = list(feat_layers).index(future_target_layer)
        self.skip = 1 + num_register_tokens
        super().__init__(*a, **kw)

    def _npy(self, hdf5_path):
        task = hdf5_path.split(os.sep)[-4]
        return os.path.join(self.feature_dir, task, os.path.basename(hdf5_path).replace(".hdf5", ".npy"))

    def __getitem__(self, idx):
        g = self.valid_indices[idx]
        ep = self.episode_metadata[np.searchsorted(self._ep_end_bounds, g, side="right")]
        t = int(g - ep["global_start"]); T = ep["length"]
        q, pad = self._get_query_indices(t, T)
        with h5py.File(ep["hdf5_path"], "r") as f:
            def take(ds, ii):
                ii = np.asarray(ii); u = np.unique(ii)
                return ds[u][np.searchsorted(u, ii)]
            act = take(f["joint_action"]["vector"], q["action"])
            if "state" in f and "vector" in f["state"]:
                st = take(f["state"]["vector"], q["state"])
            else:
                e = f["endpose"]; lg = take(e["left_gripper"], q["state"]); rg = take(e["right_gripper"], q["state"])
                st = np.concatenate([take(e["left_endpose"], q["state"]), lg.reshape(len(lg), -1), take(e["right_endpose"], q["state"]), rg.reshape(len(rg), -1)], 1)
        F = np.load(self._npy(ep["hdf5_path"]), mmap_mode="r")
        cam0 = self.camera_names[0]
        cur = np.array(F[q[cam0][0]]).view(np.int16)
        fi = max(0, min(T - 1, t + self.future_frame_offset))
        fut = np.array(F[fi, self.li_future, self.skip:]).view(np.int16)
        out = {"state": torch.from_numpy(st.astype(np.float32)), "action_sequence": torch.from_numpy(act.astype(np.float32)),
               "state_mask": pad["state_mask"], "action_mask": pad["action_mask"],
               "dino_cached": torch.from_numpy(cur), "future_cached": torch.from_numpy(fut)}
        if self.use_task_cond:
            out["task_cond"] = self.task_cond_cache[ep["task_name"]]
        return out


def make_cached_dataset(cfg, split_dir, feature_dir, val=False, max_episodes=0):
    from omegaconf import OmegaConf
    ff = cfg.model.get("future_feat", {})
    assert not (cfg.dataset.image_aug and not val), "image_aug must be off with cached features"
    return CachedFeatureDataset(
        dataset_dir=split_dir, data_mode=cfg.dataset.data_mode,
        indices_config=OmegaConf.to_container(cfg.dataset.indices_config, resolve=True),
        camera_names=list(cfg.dataset.camera_names), image_size=tuple(cfg.dataset.image_size), val=val, image_aug=False,
        task_cond_dir=cfg.dataset.task_cond_dir if cfg.model.get("use_task_cond", False) else None,
        use_future_feat=bool(ff.get("enabled", False)) if ff else False,
        future_frame_offset=cfg.dataset.get("future_frame_offset", None), max_episodes=max_episodes,
        feature_dir=feature_dir, feat_layers=list(cfg.model.vision_encoder.feat_layers),
        future_target_layer=ff.get("target_layer", -1) if ff else -1)
