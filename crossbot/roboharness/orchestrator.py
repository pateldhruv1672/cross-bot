"""RoboHarness execution loop (paper Sec. 3-4, Fig. 1).

Per episode: understanding -> decomposition + assignment (agent) -> for each stage: [Memory Bridge at the transition]
-> agent reassesses context -> execute the chosen policy natively -> record outcome in H, update the policy's episodic
bank on success, update card statistics -> agent decides continue / retry / reroute / replan -> evolution on
persistent failures (validated before retention).
"""
from __future__ import annotations
import json, time
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np

from .agent import make_agent
from .bridge import MemoryBridge
from .cards import load_cards
from .encoders import make_encoders
from .evolution import Evolution
from .memory import EpisodicBank, ExecutionLog, Node
from .motion import make_planner
from .policies import make_policy
from .routing_code import RoutingCode
from .understanding import Understanding

RUN_DEFAULTS = {"max_attempts_per_subtask": 3, "max_stages_factor": 3, "bridge_enabled": True,
                "bridge_trigger": "transition", "use_agent_routing": True, "memory_update_on_success": True,
                "memory_record_stride": 5, "understanding_enabled": True}


class RoboHarness:
    def __init__(self, cfg: Dict[str, Any], env, cards, policies, banks, encoders, agent, bridge, planner, log,
                 routing: Optional[RoutingCode] = None, run_dir: Optional[Path] = None):
        self.cfg = dict(RUN_DEFAULTS, **(cfg.get("run", {}) or {}))
        self.full_cfg = cfg
        self.env, self.cards, self.policies, self.banks = env, cards, policies, banks
        self.enc, self.agent, self.bridge, self.planner, self.log = encoders, agent, bridge, planner, log
        self.routing = routing or RoutingCode()
        self.run_dir = Path(run_dir) if run_dir else None
        self.und = Understanding(encoders, banks, bridge, cfg.get("understanding", {}))
        self.evolution = Evolution(cfg.get("evolution", {}), self)

    # ------------------------------------------------------------------ construction from one YAML experiment
    @classmethod
    def from_config(cls, cfg: Dict[str, Any], env, run_dir, root: Optional[Path] = None):
        root = Path(root or Path(__file__).resolve().parents[2])
        run_dir = Path(run_dir); run_dir.mkdir(parents=True, exist_ok=True)
        log = ExecutionLog(run_dir / "execution_log.jsonl")
        cards = load_cards(cfg["cards"], root)
        policies = {n: make_policy(c, (cfg.get("policy_overrides", {}) or {}).get(n)) for n, c in cards.items()}
        banks = {}
        for n, p in (cfg.get("banks", {}) or {}).items():
            from .config import resolve
            bp = resolve(p)
            if n in cards and (bp / "bank.json").exists():
                banks[n] = EpisodicBank.load(bp)
            else:
                log.append("warning", what="bank_missing", policy=n, path=str(bp))
        enc = make_encoders(cfg.get("encoders", {}))
        bridge = MemoryBridge(cfg.get("bridge", {}), env.layout, env.state_fn())
        planner = env.make_planner(cfg.get("planner", {})) if hasattr(env, "make_planner") else make_planner(cfg.get("planner", {}))
        agent = make_agent(cfg.get("agent", {"kind": "llm"}), log)
        h = cls(cfg, env, cards, policies, banks, enc, agent, bridge, planner, log, RoutingCode(), run_dir)
        if cfg.get("evolved_state"):
            from .config import resolve
            h.evolution.load(resolve(cfg["evolved_state"]))
        log.append("harness_config", cfg=cfg, encoders_fake=bool(getattr(enc, "fake", False)), agent=getattr(agent, "kind", "?"),
                   planner=type(planner).__name__, banks={k: len(v) for k, v in banks.items()})
        return h

    # ------------------------------------------------------------------ helpers
    def _candidates(self, subtask: str) -> List[str]:
        return [n for n, c in self.cards.items() if c.can(subtask)]

    def _evidence(self, obs, subtask, cands):
        if not self.cfg["understanding_enabled"]:
            return {"per_policy": {p: {} for p in cands}, "_o_emb": self.enc.image([obs.images[c] for c in obs.cameras]),
                    "_g_emb": self.und.text_emb(subtask)}
        return self.und.assess(obs, subtask, cands, {n: self.cards[n].data["description"] for n in cands})

    @staticmethod
    def _public(ev):
        return {k: v for k, v in ev.items() if not k.startswith("_")}

    def _choose(self, subtask, planned, ev, cands) -> str:
        stats = {p: self.cards[p].stats(subtask) for p in cands}
        ctx = {"subtask": subtask, "candidates": cands, "planned": planned, "evidence": ev.get("per_policy", {}), "stats": stats}
        choice = None
        if self.cfg["use_agent_routing"]:
            choice = self.agent.route(subtask, planned, self._public(ev), stats)
            if choice not in cands:
                choice = None
        src = "agent"
        if choice is None:
            try:
                choice = self.routing(ctx); src = f"routing_code_v{self.routing.version}"
            except Exception as e:
                self.log.append("error", where="routing_code", error=repr(e)); choice = None
        if choice not in cands:
            choice = planned if planned in cands else cands[0]; src = "fallback"
        self.log.append("route", subtask=subtask, policy=choice, source=src, planned=planned, route_ctx=json.loads(json.dumps(ctx, default=float)))
        return choice

    def _bridge(self, policy, subtask, obs, ev) -> Dict[str, Any]:
        bank = self.banks.get(policy)
        if bank is None or len(bank) == 0:
            self.log.append("bridge", subtask=subtask, policy=policy, ok=False, reason="no_bank")
            return {"executed": False}
        res = self.bridge.run(bank, subtask, ev["_g_emb"], ev["_o_emb"], obs.state_raw, self.planner, self.env.planning_context(),
                              model=(ev.get("_models") or {}).get(policy))
        out = {"executed": False, **res.summary()}
        if res.ok and res.trajectory:
            ex = self.env.execute_joint_trajectory(res.trajectory)
            out.update(executed=True, execution=ex)
        self.log.append("bridge", subtask=subtask, policy=policy, **out)
        return out

    def _execute(self, policy, subtask, plan_step, obs):
        pol = self.policies[policy]; t0 = time.time(); rec = []
        stride = int(self.cfg["memory_record_stride"])
        if pol.macro:
            r = pol.execute(self.env, subtask, plan_step) or {}
            obs = self.env.observe()
            ok = bool(r.get("ok")) and self.env.subtask_done(subtask) if self.cfg.get("verify_macro", True) else bool(r.get("ok"))
            rec = r.get("recorded_nodes", [])
            return ok, {"macro": True, "result": {k: v for k, v in r.items() if k != "recorded_nodes"}, "wall_s": time.time() - t0}, obs, rec
        pol.start(subtask, self.env.instruction())
        cap = self.env.subtask_cap(subtask); n = 0; ok = False
        while n < cap:
            if n % stride == 0:
                rec.append((obs.state_raw.copy(), obs.gripper.copy(), {c: obs.images[c] for c in obs.cameras}, dict(obs.info.get("obs_ref", {}))))
            a = pol.act(obs); obs = self.env.step(a); n += 1
            if self.env.subtask_done(subtask):
                ok = True; break
        return ok, {"macro": False, "steps": n, "cap": cap, "ended_by": "condition" if ok else "cap", "wall_s": time.time() - t0}, obs, rec

    def _update_memory(self, policy, subtask, rec, episode_id):
        if not (self.cfg["memory_update_on_success"] and rec and policy in self.banks):
            return
        g = self.und.text_emb(subtask); nodes = []
        for s, z, imgs, ref in rec:
            e = self.enc.image([imgs[c] for c in sorted(imgs)]) if isinstance(imgs, dict) and imgs else imgs
            nodes.append(Node(subtask, s, z, e, ref, g))
        tid = self.banks[policy].add_trajectory(nodes, source=f"online:{episode_id}")
        self.log.append("memory_update", policy=policy, subtask=subtask, traj=tid, nodes=len(nodes))

    # ------------------------------------------------------------------ episode
    def run_episode(self, episode: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.time(); eid = episode.get("id", str(int(t0)))
        task = episode.get("task", "default")
        self.evolution.begin_episode()
        obs = self.env.reset(episode)
        self.und.observe_poses(obs.object_poses)
        instr = self.env.instruction(); vocab = self.env.subtasks()
        self.log.append("episode_start", episode=eid, task=task, instruction=instr)
        ctx0 = {"input_quality": None}
        if self.cfg["understanding_enabled"] and vocab:
            ev0 = self._evidence(obs, vocab[0]["subtask"], self._candidates(vocab[0]["subtask"]))
            ctx0 = self._public(ev0)
        plan = self.agent.decompose(instr, vocab, self.cards, ctx0) or []
        plan = [p for p in plan if isinstance(p, dict) and p.get("subtask") in {v["subtask"] for v in vocab}]
        if not plan:
            plan = [{"subtask": v["subtask"], "policy": v.get("policy")} for v in vocab]
            self.log.append("warning", what="decomposition_invalid_using_vocabulary_order")
        prim = {v["subtask"]: v for v in vocab}
        self.log.append("plan", episode=eid, plan=plan)
        stages, t, attempts, prev = [], 0, {}, None
        override = None; max_stages = self.cfg["max_stages_factor"] * max(len(plan), 1); aborted = False
        while t < len(plan) and len(stages) < max_stages:
            g = plan[t]["subtask"]; cands = self._candidates(g)
            if not cands:
                self.log.append("error", where="no_candidate", subtask=g); aborted = True; break
            ev = self._evidence(obs, g, cands)
            choice = override if override in cands else self._choose(g, plan[t].get("policy"), ev, cands)
            override = None
            br = None
            trig = self.cfg["bridge_trigger"]
            transition = prev is not None and (trig == "always" or (trig == "transition" and (prev[0] != t or prev[1] != choice))
                                               or (trig == "policy_switch" and prev[1] != choice))
            if self.cfg["bridge_enabled"] and transition:
                br = self._bridge(choice, g, obs, ev)
                if br.get("executed"):
                    obs = self.env.observe()
                    ev = self._evidence(obs, g, cands)          # agent reassesses context after the bridge
                    c2 = self._choose(g, choice, ev, cands)
                    choice = c2
            attempts[g] = attempts.get(g, 0) + 1
            ok, fb, obs, rec = self._execute(choice, g, prim.get(g, {}), obs)
            self.und.observe_poses(obs.object_poses)
            extra = self.env.after_subtask(g, ok) or {}
            if extra.get("ok") is False:
                ok = False; fb["after_subtask"] = extra
            self.cards[choice].record(g, ok)
            self.evolution.record(task, g, choice, ok)
            if ok:
                self._update_memory(choice, g, rec, eid)
            stage = {"t": t, "subtask": g, "policy": choice, "ok": ok, "attempt": attempts[g], "bridge": br, "feedback": fb}
            stages.append(stage)
            self.log.append("stage_result", episode=eid, subtask=g, policy=choice, ok=ok, attempt=attempts[g], feedback=fb)
            alts = [p for p in cands if p != choice]
            ev_after = self._public(self._evidence(obs, g, cands)) if not ok and self.cfg["understanding_enabled"] else {}
            dec = self.agent.reassess(g, choice, {"ok": ok, **fb}, ev_after, attempts[g], alts,
                                      [p["subtask"] for p in plan[t + 1:]]) or {}
            d = dec.get("decision") or ("continue" if ok else "retry")
            if ok and d in ("retry", "reroute"):
                d = "continue"                      # a verified success is not re-executed
            self.log.append("decision", subtask=g, decision=d, policy=dec.get("policy"), why=dec.get("why"))
            prev = (t, choice)
            if d == "continue":
                if not ok:
                    aborted = True; break           # cannot continue past a failed stage
                t += 1
            elif d in ("retry", "reroute"):
                if attempts[g] >= self.cfg["max_attempts_per_subtask"]:
                    aborted = True; break
                override = dec.get("policy") if dec.get("policy") in cands else (choice if d == "retry" else (alts[0] if alts else choice))
            elif d == "replan":
                if attempts[g] >= self.cfg["max_attempts_per_subtask"]:
                    aborted = True; break
                rest = self.agent.decompose(instr, [prim[p["subtask"]] for p in plan[t:]], self.cards, ev_after) or []
                rest = [p for p in rest if isinstance(p, dict) and p.get("subtask") in prim]
                if rest:
                    plan = plan[:t] + rest
            else:
                aborted = True; break
            if not ok:
                self.evolution.maybe_evolve(task)
        success = bool(self.env.task_success()); ps = float(self.env.progress_score())
        self.evolution.end_episode(task, success)
        res = {"episode": eid, "task": task, "success": success, "progress_score": ps, "aborted": aborted,
               "stages": stages, "n_stages": len(stages), "wall_s": round(time.time() - t0, 1),
               "agent": getattr(self.agent, "kind", "?"), "encoders_fake": bool(getattr(self.enc, "fake", False)),
               "agent_calls": len(getattr(getattr(self.agent, "client", None), "calls", []) or [])}
        self.log.append("episode_end", **{k: v for k, v in res.items() if k != "stages"})
        if self.run_dir:
            with open(self.run_dir / "episodes.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(res, default=str) + "\n")
        return res

    def save_state(self, out_dir=None):
        d = Path(out_dir or (self.run_dir / "state")); d.mkdir(parents=True, exist_ok=True)
        self.evolution.save(d)
        for n, b in self.banks.items():
            b.save(d / "banks" / n)
        return d
