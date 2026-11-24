"""Evolution skills (paper Sec. 4.4, App. C.3): policy adaptation, harness refinement, metadata update.

Parameter updates share a DIRECTIONAL tuning procedure: each tunable parameter has a discrete grid; the agent chooses
increase / decrease / retain; a separate tuner maps that to the neighbouring grid value. Persistent failures trigger
retrieval of evidence from the execution log H, the agent selects updates, and each change is validated by subsequent
execution before it is retained (otherwise reverted). Validated changes persist across episodes of the SAME task
(paper Sec. 5: experience is only retained across trials of the same task). Every proposal, validation outcome and
retain/revert is appended to H.

Budget (ours; the paper gives none, DEVIATIONS.md D-EVO-2): at most `max_proposals_per_episode` and
`max_total_proposals` proposals, one pending change at a time, validation over `validation_window` episodes.
"""
from __future__ import annotations
import copy, json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DEFAULTS = {"enabled": True, "persistent_failures": 2, "max_proposals_per_episode": 1, "max_total_proposals": 20,
            "validation_window": 3, "evidence_entries": 30, "retain_scope": "task",
            "harness_grids": {"k_vis": [4, 8, 16, 32], "k_text": [64, 128, 256, 512], "eps_support": [0.05, 0.1, 0.15, 0.25, 0.4],
                              "theta_init": [0.5, 0.6, 0.7, 0.8, 0.9, 0.95], "lambda_motion": [0.05, 0.1, 0.2, 0.4, 0.8],
                              "segment_radius": [10, 20, 30, 45, 60]}}


class DirectionalTuner:
    def __init__(self, grids: Dict[str, List[Any]], values: Dict[str, Any]):
        self.grids = {k: list(v) for k, v in grids.items()}
        self.values = {}
        for k, g in self.grids.items():
            v = values.get(k, g[len(g) // 2])
            if v not in g:                         # snap an off-grid initial value to the nearest grid point
                v = min(g, key=lambda x: abs(float(x) - float(v)))
            self.values[k] = v

    def apply(self, param: str, direction: str) -> Tuple[Any, Any]:
        g = self.grids[param]; old = self.values[param]; i = g.index(old)
        j = {"increase": min(i + 1, len(g) - 1), "decrease": max(i - 1, 0)}.get(direction, i)
        self.values[param] = g[j]
        return old, g[j]

    def set(self, param, value):
        self.values[param] = value


class Evolution:
    def __init__(self, cfg: Optional[Dict[str, Any]], harness):
        self.cfg = dict(DEFAULTS, **(cfg or {}))
        self.h = harness
        hb = harness.bridge.cfg
        self.tuner = DirectionalTuner(self.cfg["harness_grids"], {k: hb.get(k) for k in self.cfg["harness_grids"]})
        for k, v in self.tuner.values.items():
            hb[k] = v
        self.policy_tuners = {p: DirectionalTuner({k: s["grid"] for k, s in c.exposed_params.items()},
                                                  {k: s["value"] for k, s in c.exposed_params.items()})
                              for p, c in harness.cards.items() if c.exposed_params}
        self.consec_fail: Dict[Tuple[str, str], int] = defaultdict(int)
        self.episode_results: Dict[str, List[bool]] = defaultdict(list)
        self.pending: Optional[Dict[str, Any]] = None
        self.total, self.this_episode = 0, 0

    # -------------------------------------------------------------- observations
    def record(self, task: str, subtask: str, policy: str, ok: bool) -> None:
        k = (task, subtask)
        self.consec_fail[k] = 0 if ok else self.consec_fail[k] + 1

    def persistent(self, task: str) -> List[str]:
        return [s for (t, s), n in self.consec_fail.items() if t == task and n >= self.cfg["persistent_failures"]]

    def tunables(self) -> Dict[str, Any]:
        return {"harness": {k: {"value": self.tuner.values[k], "grid": g} for k, g in self.tuner.grids.items()},
                **{f"policy:{p}": {k: {"value": t.values[k], "grid": g} for k, g in t.grids.items()} for p, t in self.policy_tuners.items()}}

    # -------------------------------------------------------------- episode boundary
    def begin_episode(self) -> None:
        self.this_episode = 0

    def end_episode(self, task: str, success: bool) -> None:
        self.episode_results[task].append(bool(success))
        p = self.pending
        if p is not None and p["task"] == task:
            p["window"].append(bool(success))
            if len(p["window"]) >= self.cfg["validation_window"]:
                rate = sum(p["window"]) / len(p["window"])
                keep = rate >= p["baseline"]
                (self._retain if keep else self._revert)(p)
                self.h.log.append("evolution_validation", change_id=p["id"], task=task, rate_after=rate,
                                  baseline=p["baseline"], retained=keep, window=p["window"])
                self.pending = None
        self.maybe_evolve(task)

    # -------------------------------------------------------------- proposals
    def maybe_evolve(self, task: str) -> Optional[Dict[str, Any]]:
        c = self.cfg
        if not c["enabled"] or self.pending is not None or self.total >= c["max_total_proposals"] \
                or self.this_episode >= c["max_proposals_per_episode"]:
            return None
        failing = self.persistent(task)
        if not failing:
            return None
        ev = [e for e in self.h.log.query(kinds=["stage_result", "bridge", "agent_call", "error"])
              if e.get("subtask") in failing or e["kind"] in ("bridge", "error")][-c["evidence_entries"]:]
        out = self.h.agent.evolve(ev, self.tunables(), self.h.cards, self.h.routing.source) or {}
        changes = []
        for u in out.get("param_updates", []) or []:
            try:
                tgt, prm, d = u["target"], u["param"], u.get("direction", "retain")
                if d == "retain":
                    continue
                if tgt == "harness" and prm in self.tuner.grids:
                    old, new = self.tuner.apply(prm, d); self.h.bridge.cfg[prm] = new
                    changes.append({"type": "param", "target": tgt, "param": prm, "old": old, "new": new})
                elif tgt.startswith("policy:") and tgt[7:] in self.policy_tuners and prm in self.policy_tuners[tgt[7:]].grids:
                    pn = tgt[7:]; old, new = self.policy_tuners[pn].apply(prm, d)
                    self.h.policies[pn].set_param(prm, new); self.h.cards[pn].data["exposed_params"][prm]["value"] = new
                    changes.append({"type": "param", "target": tgt, "param": prm, "old": old, "new": new})
            except Exception as e:
                self.h.log.append("error", where="evolution.param", error=repr(e))
        for cu in out.get("card_updates", []) or []:              # metadata update: evidence notes, retained as metadata
            pn = cu.get("policy")
            if pn in self.h.cards:
                key = "reliable_contexts" if cu.get("outcome") == "reliable" else "failure_contexts"
                self.h.cards[pn].data.setdefault(key, []).append({"subtask": cu.get("subtask"), "context": cu.get("context"), "source": "evolution"})
                changes.append({"type": "card", "policy": pn, "field": key})
        src = (out.get("routing_code") or "").strip()
        if src:
            try:
                ctxs = [e["route_ctx"] for e in self.h.log.query(kinds=["route"]) if e.get("route_ctx")][-20:]
                v = self.h.routing.replace(src, ctxs)
                changes.append({"type": "routing_code", "version": v})
            except Exception as e:
                self.h.log.append("evolution_rejected", what="routing_code", error=repr(e)[:500])
        self.total += 1; self.this_episode += 1
        if not changes:
            self.h.log.append("evolution_proposal", task=task, failing=failing, changes=[], why=out.get("why"))
            return None
        hist = self.episode_results[task][-c["validation_window"]:]
        cid = f"evo{self.total}"
        self.pending = {"id": cid, "task": task, "changes": changes, "baseline": (sum(hist) / len(hist)) if hist else 0.0, "window": []}
        for s in failing:
            self.consec_fail[(task, s)] = 0
        self.h.log.append("evolution_proposal", change_id=cid, task=task, failing=failing, changes=changes, why=out.get("why"))
        return self.pending

    def _retain(self, p):
        if any(ch["type"] == "routing_code" for ch in p["changes"]):
            self.h.routing.retain()

    def _revert(self, p):
        for ch in reversed(p["changes"]):
            if ch["type"] == "param" and ch["target"] == "harness":
                self.tuner.set(ch["param"], ch["old"]); self.h.bridge.cfg[ch["param"]] = ch["old"]
            elif ch["type"] == "param":
                pn = ch["target"][7:]; self.policy_tuners[pn].set(ch["param"], ch["old"])
                self.h.policies[pn].set_param(ch["param"], ch["old"]); self.h.cards[pn].data["exposed_params"][ch["param"]]["value"] = ch["old"]
            elif ch["type"] == "routing_code":
                self.h.routing.revert()

    # -------------------------------------------------------------- persistence
    def save(self, out_dir) -> None:
        d = Path(out_dir); d.mkdir(parents=True, exist_ok=True)
        (d / "evolved_params.json").write_text(json.dumps({"harness": self.tuner.values,
                                                          "policies": {p: t.values for p, t in self.policy_tuners.items()},
                                                          "pending": self.pending, "total_proposals": self.total}, indent=1, default=str))
        (d / "routing_code_history.json").write_text(json.dumps(self.h.routing.history, indent=1))
        for p, c in self.h.cards.items():
            c.save(d / "cards" / f"{p}.yaml")

    def load(self, in_dir) -> None:
        d = Path(in_dir)
        st = json.loads((d / "evolved_params.json").read_text())
        for k, v in st["harness"].items():
            if k in self.tuner.grids:
                self.tuner.set(k, v); self.h.bridge.cfg[k] = v
        for p, vals in st.get("policies", {}).items():
            for k, v in vals.items():
                if p in self.policy_tuners:
                    self.policy_tuners[p].set(k, v); self.h.policies[p].set_param(k, v)
        hist = json.loads((d / "routing_code_history.json").read_text())
        ret = [h for h in hist if h["status"] in ("retained", "initial")]
        if ret:
            self.h.routing.source = ret[-1]["source"]
            from .routing_code import compile_route
            self.h.routing.fn = compile_route(self.h.routing.source)
