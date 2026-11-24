"""Memory Bridge (paper Sec. 4.2.2 and App. C.2).

At the transition from pi_{k_t} to pi_{k_{t+1}}:
 1. anchors N_t = Retrieve_{M_{k_{t+1}}}(g_{t+1}, o_bar_t)  (text TopK, then visual TopK)
 2. expand each anchor bidirectionally inside its trajectory (same subtask, same gripper state) -> (s_ij, Delta t_ij);
    fit the linear pairwise ranking SVM f_score,t on the bank-normalised states
 3. support region R_conf,t = {s : min_{s_bar in S_ret} ||s - s_bar||_2 <= eps}
 4. s*_t = argmax_s f_score,t(s) - lambda_motion * C_motion(s_t, s)
          s.t. s in R_conf,t  cap  S_plan,t,  f_score,t(s) >= theta_score,t
    candidates are sampled, filtered and ranked; theta starts at 0.9 and drops by 0.02 per round until a feasible
    candidate is found or 10 s have elapsed; lambda_motion = 0.2.
 5. an off-the-shelf motion planner generates b_t from s_t to s*_t.

Underspecified details (score scale for theta, C_motion units, candidate sampler, K, eps, C_svm, segment length, outcome
on timeout) are configurable; defaults and reasons are in docs/roboharness/DEVIATIONS.md (D-BR-*).
"""
from __future__ import annotations
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence
import numpy as np

from .memory import EpisodicBank
from .ranksvm import RankSVMResult, fit_ranksvm
from .state import MinMaxNormalizer, StateLayout, nearest_distance

PAPER_DEFAULTS = {
    "lambda_motion": 0.2,        # paper App. C.2 (Fig. 9 example)
    "theta_init": 0.9,           # paper App. C.2
    "theta_step": 0.02,          # paper App. C.2
    "time_limit_s": 10.0,        # paper App. C.2
}
DEFAULTS = dict(PAPER_DEFAULTS, **{
    "k_text": 256, "k_vis": 8, "alpha": 0.5, "segment_radius": 30, "same_gripper": True, "gripper_threshold": 0.5,
    "eps_support": 0.15, "norm_eps": 1e-6, "c_svm": 1.0, "max_pairs": 20000, "svm_max_iter": 3000, "svm_tol": 1e-4, "svm_solver": "pg",
    "score_space": "minmax_support",     # or "raw" (literal w^T s against theta)
    "cost_space": "horizon",             # C_motion / motion_horizon_steps; or "raw" control steps
    "motion_horizon_steps": 150,
    "candidates_per_round": 256, "sample_sigma": 0.5,   # joint noise as a fraction of eps in normalised units
    "plan_top_m": 8, "include_current": True, "include_retrieved": True,
    "on_timeout": "skip",                # paper does not say; "skip" = continue without a bridge (logged)
    "seed": 0,
})


@dataclass
class LocalProgressModel:
    """f_score,t plus everything needed to evaluate candidates for one bridge construction."""
    policy: str
    subtask: str
    norm: MinMaxNormalizer
    svm: RankSVMResult
    anchors: np.ndarray
    node_ids: np.ndarray
    S_ret: np.ndarray                 # normalised collected states
    S_ret_raw: np.ndarray
    offsets: np.ndarray
    groups: np.ndarray
    score_lo: float
    score_hi: float
    cfg: Dict[str, Any]

    def raw_score(self, S_norm: np.ndarray) -> np.ndarray:
        return self.svm.score(S_norm)

    def score(self, S_norm: np.ndarray) -> np.ndarray:
        f = self.raw_score(S_norm)
        if self.cfg["score_space"] == "raw":
            return f
        return (f - self.score_lo) / max(self.score_hi - self.score_lo, 1e-9)

    def support_distance(self, S_norm: np.ndarray) -> np.ndarray:
        return nearest_distance(S_norm, self.S_ret)

    def in_support(self, S_norm: np.ndarray) -> np.ndarray:
        return self.support_distance(S_norm) <= self.cfg["eps_support"]


@dataclass
class BridgeResult:
    ok: bool
    reason: str
    target_raw: Optional[np.ndarray] = None
    target_joints: Optional[List[np.ndarray]] = None
    trajectory: Optional[List[np.ndarray]] = None
    objective: Optional[float] = None
    score: Optional[float] = None
    motion_steps: Optional[float] = None
    theta_final: Optional[float] = None
    rounds: int = 0
    elapsed_s: float = 0.0
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    def summary(self) -> Dict[str, Any]:
        return {"ok": self.ok, "reason": self.reason, "objective": self.objective, "score": self.score,
                "motion_steps": self.motion_steps, "theta_final": self.theta_final, "rounds": self.rounds,
                "elapsed_s": round(self.elapsed_s, 3), **self.diagnostics}


class MemoryBridge:
    def __init__(self, cfg: Optional[Dict[str, Any]] = None, layout: Optional[StateLayout] = None,
                 state_fn: Optional[Callable[[List[np.ndarray]], np.ndarray]] = None, clock: Callable[[], float] = time.monotonic):
        """layout/state_fn let the bridge sample candidates in JOINT space and rebuild the full raw state s~
        (EE pose from forward kinematics + joints). Without state_fn candidates are the retrieved states themselves."""
        self.cfg = dict(DEFAULTS, **(cfg or {}))
        self.layout, self.state_fn, self.clock = layout, state_fn, clock

    # ------------------------------------------------------------------ step 1-2
    def build(self, bank: EpisodicBank, subtask: str, g_emb: np.ndarray, o_emb: Dict[str, np.ndarray]) -> Optional[LocalProgressModel]:
        c = self.cfg
        if len(bank) == 0:
            return None
        anchors, _ = bank.retrieve(g_emb, o_emb, c["k_text"], c["k_vis"], c["alpha"])
        if len(anchors) == 0:
            return None
        ids, offs, grp = [], [], []
        for gi, a in enumerate(anchors):
            seg = bank.expand(int(a), c["segment_radius"], c["same_gripper"], c["gripper_threshold"])
            ids.append(seg.node_ids); offs.append(seg.offsets); grp.append(np.full(len(seg.node_ids), gi))
        ids, offs, grp = np.concatenate(ids), np.concatenate(offs), np.concatenate(grp)
        norm = bank.normalizer(c["norm_eps"])
        S_raw = bank.S_raw[ids]; S = norm(S_raw)
        svm = fit_ranksvm(S, offs, C=c["c_svm"], max_pairs=c["max_pairs"], seed=c["seed"], max_iter=c["svm_max_iter"],
                          tol=c["svm_tol"], solver=c["svm_solver"])
        f = svm.score(S)
        return LocalProgressModel(bank.policy, subtask, norm, svm, anchors, ids, S, S_raw, offs, grp,
                                  float(f.min()), float(f.max()), c)

    # ------------------------------------------------------------------ understanding skill (App. C.1)
    def compatibility(self, model: Optional[LocalProgressModel], s_raw: np.ndarray) -> Dict[str, Any]:
        if model is None:
            return {"available": False}
        s = model.norm(np.asarray(s_raw)[None])
        d = float(model.support_distance(s)[0])
        return {"available": True, "support_distance": d, "in_support": d <= self.cfg["eps_support"],
                "progress_score": float(model.score(s)[0]), "eps_support": self.cfg["eps_support"],
                "n_anchors": int(len(model.anchors)), "n_states": int(len(model.node_ids))}

    # ------------------------------------------------------------------ candidates
    def _candidates(self, model: LocalProgressModel, s_raw_now: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        c = self.cfg; out = []
        if c["include_current"]:
            out.append(np.asarray(s_raw_now, float)[None])
        if c["include_retrieved"]:
            out.append(model.S_ret_raw)
        if self.state_fn is not None and self.layout is not None and c["candidates_per_round"] > 0:
            js = self.layout.joint_slice()
            base = model.S_ret_raw[rng.integers(0, len(model.S_ret_raw), size=c["candidates_per_round"])]
            sigma = c["sample_sigma"] * c["eps_support"] / np.sqrt(max(self.layout.dim, 1))
            noise = rng.standard_normal((len(base), js.stop - js.start)) * sigma * model.norm.scale[js]
            J = base[:, js] + noise
            rows = []
            for j in J:
                parts, i = [], 0
                for d in self.layout.dof_per_arm:
                    parts.append(j[i:i + d]); i += d
                rows.append(self.state_fn(parts))
            out.append(np.stack(rows))
        return np.vstack(out)

    def _motion_cost(self, steps: float) -> float:
        c = self.cfg
        return float(steps) / c["motion_horizon_steps"] if c["cost_space"] == "horizon" else float(steps)

    # ------------------------------------------------------------------ steps 3-5
    def select(self, model: Optional[LocalProgressModel], s_raw_now: np.ndarray, planner, plan_ctx: Optional[Dict] = None) -> BridgeResult:
        """planner: object with estimate_steps(j_from, j_to) and plan(j_from, j_to, ctx) -> {"ok", "trajectory", "steps"}."""
        c = self.cfg; t0 = self.clock()
        if model is None:
            return BridgeResult(False, "no_memory", elapsed_s=0.0)
        if self.layout is None:
            raise ValueError("MemoryBridge.select needs a StateLayout to split joints")
        rng = np.random.default_rng(c["seed"])
        j_now = self.layout.joints(s_raw_now)
        theta = c["theta_init"]; rounds = 0; tried = 0
        diag: Dict[str, Any] = {"n_support_last": 0, "n_above_last": 0, "plans_tried": 0}
        while True:
            rounds += 1
            C = self._candidates(model, s_raw_now, rng)
            S = model.norm(C)
            keep = model.in_support(S)
            f = model.score(S)
            above = keep & (f >= theta)
            diag["n_support_last"], diag["n_above_last"] = int(keep.sum()), int(above.sum())
            idx = np.nonzero(above)[0]
            if len(idx):
                est = np.array([planner.estimate_steps(j_now, self.layout.joints(C[i])) for i in idx])
                obj_est = f[idx] - c["lambda_motion"] * np.array([self._motion_cost(e) for e in est])
                best = None
                for k in np.argsort(-obj_est, kind="stable")[:c["plan_top_m"]]:
                    i = idx[k]; tried += 1
                    jt = self.layout.joints(C[i])
                    if np.allclose(np.concatenate(jt), np.concatenate(j_now), atol=1e-6):
                        r = {"ok": True, "trajectory": [], "steps": 0}
                    else:
                        r = planner.plan(j_now, jt, dict(plan_ctx or {}, target_raw=C[i]))
                    if not r.get("ok"):
                        continue
                    obj = float(f[i] - c["lambda_motion"] * self._motion_cost(r["steps"]))
                    if best is None or obj > best[0]:
                        best = (obj, i, r)
                    if self.clock() - t0 > c["time_limit_s"]:
                        break
                diag["plans_tried"] = tried
                if best is not None:
                    obj, i, r = best
                    return BridgeResult(True, "selected", C[i], self.layout.joints(C[i]), r.get("trajectory"), obj, float(f[i]),
                                        float(r["steps"]), theta, rounds, self.clock() - t0, diag)
            if self.clock() - t0 > c["time_limit_s"]:
                return BridgeResult(False, "timeout", theta_final=theta, rounds=rounds, elapsed_s=self.clock() - t0, diagnostics=diag)
            theta -= c["theta_step"]

    def run(self, bank: EpisodicBank, subtask: str, g_emb, o_emb, s_raw_now, planner, plan_ctx=None, model=None) -> BridgeResult:
        """model: a LocalProgressModel already built for the same (bank, subtask, observation), e.g. by the
        state-compatibility understanding skill; rebuilt otherwise."""
        model = model if model is not None else self.build(bank, subtask, g_emb, o_emb)
        res = self.select(model, s_raw_now, planner, plan_ctx)
        if model is not None:
            res.diagnostics.update({"n_anchors": int(len(model.anchors)), "n_states": int(len(model.node_ids)),
                                    "svm_pairs": model.svm.n_pairs, "svm_converged": model.svm.converged,
                                    "svm_train_pair_acc": model.svm.stats.get("train_pair_accuracy")})
        return res
