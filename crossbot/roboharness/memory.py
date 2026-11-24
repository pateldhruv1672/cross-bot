"""Policy-specific episodic memory banks M_i and the execution log H (paper Sec. 4.2.1, App. C.2).

A bank stores SUCCESSFUL trajectories xi = (n_1..n_L) of temporally linked nodes. Each node n records the subtask
instruction g(n), the observation o(n) (stored as a reference + frozen embeddings), the raw robot state s~(n), the gripper
state z(n), and text / visual embeddings (SigLIP2, DINOv2, BGE).

Retrieval is hierarchical:  N~ = TopK_{K_text} sim_text(g, g(n));   N = TopK_{K_vis} over N~ of sim_vis(o, o(n)).
Nodes of one subtask share an identical instruction, so the text stage produces exact ties; the K_text cut keeps every
node tied with the K_text-th score (DEVIATIONS.md D-RET-1) instead of an arbitrary index-order cut.
"""
from __future__ import annotations
import json, os, time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
import numpy as np

from .state import MinMaxNormalizer


def _unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float32)
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, 1e-12)


@dataclass
class Node:
    subtask: str
    state_raw: np.ndarray                 # s~(n)
    gripper: np.ndarray                   # z(n)
    vis_emb: Dict[str, np.ndarray]        # {"siglip": (D,), "dino": (D,)}; multi-camera embeddings are averaged per encoder
    obs_ref: Dict[str, Any] = field(default_factory=dict)   # where o(n) lives (dataset, episode, frame) or an image path
    text_emb: Optional[np.ndarray] = None


@dataclass
class Segment:
    """Local trajectory segment around one anchor (bridge training data): states, signed offsets Delta t, node ids."""
    anchor: int
    node_ids: np.ndarray
    offsets: np.ndarray


class EpisodicBank:
    """Arrays over all nodes of one policy's successful trajectories, plus trajectory boundaries."""
    VERSION = 1

    def __init__(self, policy: str, state_dim: int, gripper_dim: int, emb_dims: Dict[str, int], text_dim: int):
        self.policy = policy
        self.state_dim, self.gripper_dim = state_dim, gripper_dim
        self.emb_dims, self.text_dim = dict(emb_dims), text_dim
        self.S_raw = np.zeros((0, state_dim), np.float64)
        self.Z = np.zeros((0, gripper_dim), np.float32)
        self.vis = {k: np.zeros((0, d), np.float32) for k, d in self.emb_dims.items()}
        self.traj_of = np.zeros((0,), np.int64)
        self.t_of = np.zeros((0,), np.int64)
        self.sub_of = np.zeros((0,), np.int64)
        self.subtasks: List[str] = []
        self.sub_text = np.zeros((0, text_dim), np.float32)
        self.obs_refs: List[Dict[str, Any]] = []
        self.trajs: List[Dict[str, Any]] = []        # {"id", "start", "end", "source", "added_at", "meta"}

    # ------------------------------------------------------------------ update
    def _sub_id(self, g: str, text_emb: Optional[np.ndarray]) -> int:
        if g in self.subtasks:
            return self.subtasks.index(g)
        if text_emb is None:
            raise ValueError(f"new subtask {g!r} needs a text embedding")
        self.subtasks.append(g)
        self.sub_text = np.vstack([self.sub_text, _unit(text_emb)[None]])
        return len(self.subtasks) - 1

    def add_trajectory(self, nodes: Sequence[Node], source: str = "", meta: Optional[Dict] = None) -> int:
        """Append one successful trajectory (paper: successful executions update M_i with linked nodes)."""
        if not nodes:
            raise ValueError("empty trajectory")
        tid = len(self.trajs); start = len(self.traj_of)
        S = np.stack([np.asarray(n.state_raw, np.float64) for n in nodes])
        Z = np.stack([np.asarray(n.gripper, np.float32).reshape(-1) for n in nodes])
        if S.shape[1] != self.state_dim or Z.shape[1] != self.gripper_dim:
            raise ValueError(f"state/gripper dims {S.shape[1]}/{Z.shape[1]} != bank {self.state_dim}/{self.gripper_dim}")
        sub = np.array([self._sub_id(n.subtask, n.text_emb) for n in nodes], np.int64)
        self.S_raw = np.vstack([self.S_raw, S]); self.Z = np.vstack([self.Z, Z])
        for k in self.vis:
            self.vis[k] = np.vstack([self.vis[k], _unit(np.stack([n.vis_emb[k] for n in nodes]))])
        self.traj_of = np.concatenate([self.traj_of, np.full(len(nodes), tid)])
        self.t_of = np.concatenate([self.t_of, np.arange(len(nodes))])
        self.sub_of = np.concatenate([self.sub_of, sub])
        self.obs_refs.extend([dict(n.obs_ref) for n in nodes])
        self.trajs.append({"id": tid, "start": start, "end": start + len(nodes), "source": source,
                           "added_at": time.time(), "meta": meta or {}})
        return tid

    def __len__(self) -> int:
        return int(self.S_raw.shape[0])

    # ------------------------------------------------------------------ retrieval
    def normalizer(self, eps: float = 1e-6) -> MinMaxNormalizer:
        """Element-wise ranges of the raw states stored in this bank NOW (paper: l_t, u_t at bridge time t)."""
        return MinMaxNormalizer.fit(self.S_raw, eps=eps)

    def sim_text(self, g_emb: np.ndarray) -> np.ndarray:
        if not len(self):
            return np.zeros(0)
        per_sub = self.sub_text @ _unit(g_emb)
        return per_sub[self.sub_of]

    def sim_vis(self, o_emb: Dict[str, np.ndarray], alpha: float, idx: Optional[np.ndarray] = None) -> np.ndarray:
        """alpha * cos(SigLIP2) + (1 - alpha) * cos(DINOv2) (paper App. C.1)."""
        idx = np.arange(len(self)) if idx is None else idx
        s = alpha * (self.vis["siglip"][idx] @ _unit(o_emb["siglip"]))
        return s + (1 - alpha) * (self.vis["dino"][idx] @ _unit(o_emb["dino"]))

    def retrieve(self, g_emb: np.ndarray, o_emb: Dict[str, np.ndarray], k_text: int, k_vis: int, alpha: float,
                 ties: bool = True) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """Retrieve_{M_i}(g, o) -> node ids N (best first) and the scores used."""
        st = self.sim_text(g_emb)
        if st.size == 0:
            return np.zeros(0, np.int64), {"text": st, "vis": st}
        order = np.argsort(-st, kind="stable")
        k = min(k_text, len(order))
        if ties and k < len(order):
            cut = st[order[k - 1]]
            cand = order[st[order] >= cut - 1e-7]
        else:
            cand = order[:k]
        sv = self.sim_vis(o_emb, alpha, cand)
        top = np.argsort(-sv, kind="stable")[:min(k_vis, len(cand))]
        return cand[top], {"text": st[cand[top]], "vis": sv[top]}

    def expand(self, anchor: int, radius: int, same_gripper: bool = True, gripper_threshold: float = 0.5) -> Segment:
        """Bidirectional expansion of the anchor's trajectory preserving subtask (and gripper state, App. C.2)."""
        tid = int(self.traj_of[anchor]); tr = self.trajs[tid]
        g = self.sub_of[anchor]; zb = self.Z[anchor] > gripper_threshold
        ids = [anchor]
        for step in (-1, 1):
            i = anchor
            for _ in range(radius):
                i += step
                if i < tr["start"] or i >= tr["end"] or self.sub_of[i] != g:
                    break
                if same_gripper and not np.array_equal(self.Z[i] > gripper_threshold, zb):
                    break
                ids.append(i)
        ids = np.array(sorted(ids), np.int64)
        return Segment(anchor=anchor, node_ids=ids, offsets=(self.t_of[ids] - self.t_of[anchor]).astype(np.float64))

    # ------------------------------------------------------------------ persistence
    def save(self, path: os.PathLike) -> None:
        p = Path(path); p.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p / "bank.npz", S_raw=self.S_raw, Z=self.Z, traj_of=self.traj_of, t_of=self.t_of,
                            sub_of=self.sub_of, sub_text=self.sub_text, **{f"vis_{k}": v for k, v in self.vis.items()})
        meta = {"version": self.VERSION, "policy": self.policy, "state_dim": self.state_dim, "gripper_dim": self.gripper_dim,
                "emb_dims": self.emb_dims, "text_dim": self.text_dim, "subtasks": self.subtasks, "trajs": self.trajs}
        (p / "bank.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        with open(p / "obs_refs.jsonl", "w", encoding="utf-8") as f:
            for r in self.obs_refs:
                f.write(json.dumps(r) + "\n")

    @classmethod
    def load(cls, path: os.PathLike) -> "EpisodicBank":
        p = Path(path); meta = json.loads((p / "bank.json").read_text(encoding="utf-8"))
        b = cls(meta["policy"], meta["state_dim"], meta["gripper_dim"], meta["emb_dims"], meta["text_dim"])
        d = np.load(p / "bank.npz")
        b.S_raw, b.Z, b.traj_of, b.t_of, b.sub_of, b.sub_text = d["S_raw"], d["Z"], d["traj_of"], d["t_of"], d["sub_of"], d["sub_text"]
        b.vis = {k: d[f"vis_{k}"] for k in meta["emb_dims"]}
        b.subtasks, b.trajs = meta["subtasks"], meta["trajs"]
        ref = p / "obs_refs.jsonl"
        b.obs_refs = [json.loads(l) for l in open(ref, encoding="utf-8")] if ref.exists() else [{} for _ in range(len(b))]
        return b

    def copy(self) -> "EpisodicBank":
        b = EpisodicBank(self.policy, self.state_dim, self.gripper_dim, self.emb_dims, self.text_dim)
        b.S_raw, b.Z, b.traj_of, b.t_of, b.sub_of = self.S_raw.copy(), self.Z.copy(), self.traj_of.copy(), self.t_of.copy(), self.sub_of.copy()
        b.vis = {k: v.copy() for k, v in self.vis.items()}; b.subtasks = list(self.subtasks); b.sub_text = self.sub_text.copy()
        b.obs_refs = [dict(r) for r in self.obs_refs]; b.trajs = [dict(t) for t in self.trajs]
        return b


class ExecutionLog:
    """Chronological agent-level trace H (successes AND failures): context, invocations, messages, observations refs,
    actions, feedback/errors, bridge executions, outcomes, evolution actions and whether each change was retained."""

    def __init__(self, path: Optional[os.PathLike] = None):
        self.path = Path(path) if path else None
        self.entries: List[Dict[str, Any]] = []
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if self.path.exists():
                self.entries = [json.loads(l) for l in open(self.path, encoding="utf-8") if l.strip()]

    def append(self, kind: str, **data) -> Dict[str, Any]:
        e = {"i": len(self.entries), "t": time.time(), "kind": kind, **_jsonable(data)}
        self.entries.append(e)
        if self.path:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(e) + "\n")
        return e

    def query(self, kinds: Optional[Iterable[str]] = None, last: Optional[int] = None, **match) -> List[Dict[str, Any]]:
        ks = set(kinds) if kinds else None
        out = [e for e in self.entries if (ks is None or e["kind"] in ks) and all(e.get(k) == v for k, v in match.items())]
        return out[-last:] if last else out


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist() if x.size <= 64 else {"array_shape": list(x.shape)}
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    return x
