"""Action-target and normalization options for the Cross-Bot LiLa-WAM adapter.

Config (top level, optional; the defaults reproduce upstream LiLa-WAM exactly):
  action_space:
    target: absolute | delta_state   # delta_state: dims with delta_state_index[i] >= 0 are predicted as
                                     #   a[t+k][i] - s[t][delta_state_index[i]] (arm joints); others stay absolute
                                     #   (grippers, hand commands, base commands)
    norm: minmax | std | p1p99       # per dimension: minmax -> [min, max] to [-1, 1] (upstream);
                                     #   std -> (x - mean) / std;  p1p99 -> [p1, p99] to [-1, 1] (not clipped)
    delta_state_index: [...]         # per action dim, the state dim it is relative to, or -1
    stats_path: <file>               # stats_v2 file from compute_stats.py (needed unless absolute+minmax)
The state is normalized with the same `norm` mode and the state statistics.
Constant dimensions keep scale 1 (upstream guard: denominator < 1e-6 -> 1)."""
import json
import torch

UPSTREAM_KEY = "robotwin2"


class ActionSpace:
    def __init__(self, cfg, upstream_stats_path):
        a = cfg.get("action_space", None) or {}
        self.target = str(a.get("target", "absolute")); self.norm = str(a.get("norm", "minmax"))
        assert self.target in ("absolute", "delta_state") and self.norm in ("minmax", "std", "p1p99"), (self.target, self.norm)
        D = int(cfg.common.action_dim)
        idx = list(a.get("delta_state_index", [-1] * D)) if self.target == "delta_state" else [-1] * D
        assert len(idx) == D, "delta_state_index needs one entry per action dim"
        self.didx = torch.tensor(idx, dtype=torch.long); self.dmask = self.didx >= 0
        if self.target == "absolute" and self.norm == "minmax":
            st = json.load(open(upstream_stats_path))[UPSTREAM_KEY]; akey = None   # exactly the upstream statistics
        else:
            path = a.get("stats_path")
            assert path, "action_space.stats_path (compute_stats.py v2 output) is required for this option"
            full = json.load(open(path)); st = {"state": full["state"]}
            akey = "action_delta_state" if self.target == "delta_state" else "action"
            st["action"] = full[akey]
            if self.target == "delta_state":
                assert full.get("delta_state_index") == idx and int(full.get("chunk", -1)) == int(cfg.common.action_chunk_size), \
                    "stats file was computed for a different delta_state_index or chunk size"
        self.stats_key = akey or UPSTREAM_KEY
        self.a_off, self.a_scale = self._affine(st["action"]); self.s_off, self.s_scale = self._affine(st["state"])

    def _affine(self, s):
        """x_norm = (x - off) / scale."""
        if self.norm == "minmax":
            lo, hi = torch.tensor(s["min"]), torch.tensor(s["max"])
        elif self.norm == "p1p99":
            lo, hi = torch.tensor(s["p01"]), torch.tensor(s["p99"])
        else:
            m, sd = torch.tensor(s["mean"]), torch.tensor(s["std"])
            sd = torch.where(sd < 1e-6, torch.ones_like(sd), sd)
            return m.double(), sd.double()
        den = hi - lo; den = torch.where(den < 1e-6, torch.ones_like(den), den)
        return (lo + den / 2).double(), (den / 2).double()      # (x - lo) / den * 2 - 1 == (x - mid) / (den / 2)

    def unit(self):
        """Size of one normalized unit per action dim, in the action's own units (rad for joints)."""
        return self.a_scale.float().tolist()

    def _t(self, v, like):
        return v.to(device=like.device, dtype=like.dtype)

    def _state_ref(self, action, state):
        s = state.reshape(state.shape[0], 1, -1) if state.dim() != 3 else state[:, -1:]
        ref = torch.zeros_like(action[:, :1])
        if self.dmask.any():
            m = self.dmask.to(action.device)
            ref[..., m] = s[..., self.didx[self.dmask].to(action.device)].to(action.dtype)
        return ref

    def encode(self, action, state):
        """absolute action chunk (B, L, D) + state (B, 1, S) -> normalized training target."""
        x = action - self._state_ref(action, state)
        return (x - self._t(self.a_off, x)) / self._t(self.a_scale, x)

    def decode(self, xnorm, state):
        """normalized prediction (B, L, D) -> absolute action chunk."""
        x = xnorm * self._t(self.a_scale, xnorm) + self._t(self.a_off, xnorm)
        return x + self._state_ref(x, state)

    def norm_state(self, state):
        return (state - self._t(self.s_off, state)) / self._t(self.s_scale, state)

    def describe(self):
        return {"target": self.target, "norm": self.norm, "stats_key": self.stats_key,
                "delta_dims": self.dmask.nonzero().flatten().tolist(), "unit_per_dim": [round(u, 5) for u in self.unit()]}
