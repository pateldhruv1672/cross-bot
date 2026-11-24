"""Read the Cross-Bot coffee LeRobot v3 dataset (crossbot-serve100-rgb) without the LeRobot package: parquet for
state/action, torchcodec (or PyAV) for the AV1 camera videos. Used to build episodic banks and by the replay smoke."""
from __future__ import annotations
import glob, json, os
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence
import numpy as np

CAMS = ("left_wrist", "right_wrist", "bird_eye")


class LeRobotEpisodes:
    def __init__(self, root: os.PathLike):
        import pandas as pd
        self.root = Path(os.path.expanduser(str(root)))
        self.info = json.loads((self.root / "meta/info.json").read_text())
        self.fps = float(self.info["fps"])
        ef = sorted(glob.glob(str(self.root / "meta/episodes/chunk-*/*.parquet")))
        self.episodes = pd.concat([pd.read_parquet(f) for f in ef]).set_index("episode_index").sort_index()
        self.split = json.loads((self.root / "split.json").read_text()) if (self.root / "split.json").exists() else {}
        self._data = {}

    def task(self, ep: int) -> str:
        t = self.episodes.loc[ep, "tasks"]
        return str(t[0] if hasattr(t, "__len__") and not isinstance(t, str) else t)

    def length(self, ep: int) -> int:
        return int(self.episodes.loc[ep, "length"])

    def frames(self, ep: int):
        """DataFrame rows of one episode (observation.state, action, timestamp, frame_index)."""
        import pandas as pd
        r = self.episodes.loc[ep]
        f = self.root / f"data/chunk-{int(r['data/chunk_index']):03d}/file-{int(r['data/file_index']):03d}.parquet"
        if f not in self._data:
            self._data[f] = pd.read_parquet(f)
        d = self._data[f]
        return d[d["episode_index"] == ep].sort_values("frame_index")

    def states(self, ep: int) -> np.ndarray:
        return np.stack(self.frames(ep)["observation.state"].to_numpy()).astype(np.float64)

    def actions(self, ep: int) -> np.ndarray:
        return np.stack(self.frames(ep)["action"].to_numpy()).astype(np.float64)

    def video_path(self, ep: int, cam: str):
        r = self.episodes.loc[ep]; k = f"videos/observation.images.{cam}"
        p = self.root / f"videos/observation.images.{cam}/chunk-{int(r[k + '/chunk_index']):03d}/file-{int(r[k + '/file_index']):03d}.mp4"
        return p, float(r[k + "/from_timestamp"])

    def image(self, ep: int, frame: int, cam: str) -> np.ndarray:
        p, t0 = self.video_path(ep, cam)
        dec = _decoder(str(p))
        t = t0 + frame / self.fps
        try:
            fr = dec.get_frames_played_at(seconds=[t]).data[0]       # torchcodec (3, H, W) uint8
            return fr.permute(1, 2, 0).numpy()
        except AttributeError:
            return dec(t)


@lru_cache(maxsize=16)
def _decoder(path: str):
    try:
        from torchcodec.decoders import VideoDecoder
        return VideoDecoder(path)
    except Exception:
        import av
        def at(t, _p=path):
            with av.open(_p) as c:
                s = c.streams.video[0]; c.seek(int(t / s.time_base), stream=s, backward=True)
                for f in c.decode(s):
                    if f.time is not None and f.time >= t - 1e-3:
                        return f.to_ndarray(format="rgb24")
            raise ValueError(f"no frame at {t} in {_p}")
        return at


def runs_of(split: Dict, which: str = "val_all") -> List[List[int]]:
    """Group episode ids into serving runs of 4 consecutive skills (split.json keeps all skills of a run together)."""
    ids = sorted(split.get(which, []))
    runs, cur = [], []
    for i in ids:
        if cur and i != cur[-1] + 1:
            runs.append(cur); cur = []
        cur.append(i)
        if len(cur) == 4:
            runs.append(cur); cur = []
    if cur:
        runs.append(cur)
    return runs
