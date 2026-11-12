"""Task-allocation strategies for the per-robot runtime (paper strategy S8, experiment E5; docs/strategies/alloc.md).

Every strategy runs INSIDE one robot's own runtime (crossbot/runtime/robot.py) and talks to its peers only through the
shared handover log (crossbot.memory.events.EventLog): claims/leases are store transitions; deliberation messages are
`alloc_*` notices published on the task (EventLog.publish, idempotent event ids, broadcast to robots with the task's
required capabilities). There is no fleet allocator, leader or sequencer: each robot applies the same rule (or its own
LLM) to what it reads from the log and decides for itself.

  claim        default, unchanged behaviour of main: first capable robot claims; robots outside the kind's `prefer`
               role hint wait defer_s first (atomic claim + lease decides races).
  fixed        static assignment: a deployment-time table kind -> robot (static_assignment(), the legacy role-hint
               allocation frozen at startup). Producers address offers to that robot (EventLog recipient); nobody else
               may take them, whatever the load.
  discussion   resume-grounded group discussion (EMOS-style, but without EMOS's central discussion leader): every
               capable idle robot posts an alloc_argument with its resume facts and a cost estimate from its resume,
               the skill catalog, its policy registry and its memory; when every capable peer on the roster has spoken
               (or window_s has passed) the winner is chosen from the shared transcript, by the shared deterministic
               rule (variant det) or by each robot's own LLM (variant llm), and the winner posts alloc_commit + claims.
  negotiation  peer negotiation (contract-net style, bilateral): the first capable idle robot posts alloc_propose with
               its cost; peers that are clearly cheaper post alloc_counter within window_s; the proposer then keeps the
               task (alloc_commit + claim) or posts alloc_yield to the best counter, which commits and claims. Variant
               det decides by cost; variant llm lets the robots' LLMs decide whether to counter and whether to yield.

Safety net shared by discussion/negotiation: a commit not followed by the committer's claim within commit_grace_s is
ignored, and a task still unallocated stall_s after a robot first saw it falls back to claim (counted as a stall).
Store guarantees (one claimant, fencing tokens, leases) are unchanged for every strategy.
"""
from __future__ import annotations
import hashlib, json, threading, time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from ..core.capability import skill_gaps
from ..tasks import handover as H
from ..tasks.allocate import PREFER_BONUS_S, STATUS_PENALTY_S

STRATEGIES = ("claim", "fixed", "discussion", "negotiation")
VARIANTS = ("det", "llm")
ALLOC_KINDS = ("alloc_argument", "alloc_abstain", "alloc_commit", "alloc_propose", "alloc_counter", "alloc_yield")
REF_NAV_SPEED_MPS = 0.5          # catalog navigate_to nominal duration is taken to be at this speed
SPATIAL = ("reach", "near")


# ---------------------------------------------------------------- static assignment (fixed baseline)
def static_assignment(pack, resumes: Dict[str, Any], catalog, registry, fleet: Sequence[str]) -> Dict[str, Optional[str]]:
    """Deployment-time table handover kind -> robot id. Capable = no skill gap for any required/recipe skill;
    among capable robots the pack's role hint (`prefer`: embodiment class or robot id) wins, ties by robot id.
    Frozen for the whole run: this is the fixed-allocation baseline, not a decision made at run time."""
    out: Dict[str, Optional[str]] = {}
    for kind in sorted(pack.handovers):
        k = pack.handovers[kind]
        skills = sorted(set(k.required_skills) | {s.skill for s in k.recipe})
        cap = [r for r in sorted(fleet) if not any(skill_gaps(resumes[r], s, catalog, registry) for s in skills)]
        pref = [r for r in cap if r in k.prefer or resumes[r].embodiment_class in k.prefer]
        out[kind] = (pref or cap or [None])[0]
    return out


# ---------------------------------------------------------------- resume-grounded cost model
def resume_summary(rt) -> Dict[str, Any]:
    r = rt.resume
    return {"robot": rt.me, "embodiment": r.embodiment_class, "description": r.identity.description,
            "mobile": r.mobile, "nav_speed_mps": (r.locomotion.nav_speed_mps if r.locomotion else None),
            "arms": len(r.arms), "hands": len(r.hands()), "payload_kg": r.payload(1), "perception_range_m": r.perception_range(),
            "sensors": r.sensor_kinds(), "skills": list(rt.caps)}


def estimate(rt, k, params: Dict[str, Any], load_s: float = 0.0) -> Dict[str, Any]:
    """Seconds this robot expects to need for handover kind `k` with `params`, from its OWN resume (mobility, nav speed),
    the skill catalog (nominal durations), its policy registry (status penalty, as the legacy allocator) and its own
    memory (current `near` / `located_in`). Target poses are not in deployment memory, so each change of spatial target
    costs one nominal navigation scaled by the resume's nav speed. Lower is better."""
    r, cat = rt.resume, rt.catalog
    skills_s = penalty_s = travel_s = 0.0
    near = rt.canvas.g.current(rt.me, "near")
    loc = rt.canvas.g.current(rt.me, "located_in")
    cur = near.obj if near is not None else None
    nav_s = cat.get("navigate_to").nominal_s * (REF_NAV_SPEED_MPS / r.locomotion.nav_speed_mps) if r.mobile else 0.0
    for step in k.recipe:
        sp = cat.get(step.skill)
        p = H.subst(step.params, params)
        skills_s += sp.nominal_s
        _, impl, _ = rt.registry.resolve(r, cat.canonical(step.skill))
        penalty_s += STATUS_PENALTY_S.get(impl.status if impl else "planned", 40.0)
        if not r.mobile:
            continue
        if sp.name == "survey":
            ts = p.get("targets") if isinstance(p.get("targets"), list) else [p.get("targets")]
            if not (loc is not None and loc.obj in ts):
                travel_s += nav_s
            cur = None
            continue
        if sp.name in ("navigate_to", "carry"):
            cur = p.get("dest") or p.get("target"); continue
        tgt = next((p.get(c.b) for c in sp.pre if c.pred in SPATIAL and c.a == "self" and c.b in p), None)
        if tgt is not None and tgt != cur and not H.unbound(tgt):
            travel_s += nav_s; cur = tgt
    preferred = bool(rt.preferred(k)) and bool(k.prefer)
    bonus = PREFER_BONUS_S if preferred else 0.0
    total = skills_s + penalty_s + travel_s + load_s - bonus
    return {"cost_s": round(total, 1), "skills_s": round(skills_s, 1), "status_penalty_s": round(penalty_s, 1),
            "travel_s": round(travel_s, 1), "load_s": round(load_s, 1), "prefer_bonus_s": bonus, "preferred": preferred}


# ---------------------------------------------------------------- LLM used for allocation decisions
class AllocLLM:
    """OpenAI-compatible chat endpoint for allocation decisions with explicit temperature/seed; logs every call.
    Configuration comes from crossbot.vlm.OpenAICompatibleVLM (CROSSBOT_VLM_* env / ~/.config/crossbot/vllm.env)."""

    def __init__(self, temperature: float = 0.0, seed: int = 0, max_tokens: int = 512, timeout: float = 120.0, log_path: Optional[str] = None,
                 base_url: Optional[str] = None, api_key: Optional[str] = None, model: Optional[str] = None, max_concurrent: int = 2):
        from ..vlm import OpenAICompatibleVLM
        v = OpenAICompatibleVLM(base_url=base_url, api_key=api_key, model=model)
        self.base_url, self.api_key, self.model = v.base_url, v.api_key, v.model
        self.temperature, self.seed, self.max_tokens, self.timeout = float(temperature), int(seed), int(max_tokens), timeout
        self.log_path, self.calls = log_path, []
        self.sem = threading.BoundedSemaphore(max_concurrent)

    def json(self, prompt: str, kind: str = "", robot: str = "", seed_offset: int = 0) -> Dict[str, Any]:
        import requests
        from ..vlm import parse_json
        rec = {"kind": kind, "robot": robot, "model": self.model, "temperature": self.temperature, "seed": self.seed + seed_offset,
               "prompt_sha": hashlib.sha256(prompt.encode()).hexdigest()[:16], "prompt": prompt, "t_wall": time.time()}
        t0 = time.monotonic()
        try:
            with self.sem:
                r = requests.post(self.base_url + "/chat/completions", timeout=self.timeout,
                                  headers={"Authorization": "Bearer " + self.api_key} if self.api_key else {},
                                  json={"model": self.model, "messages": [{"role": "user", "content": prompt}], "max_tokens": self.max_tokens,
                                        "temperature": self.temperature, "seed": self.seed + seed_offset,
                                        "response_format": {"type": "json_object"}, "chat_template_kwargs": {"enable_thinking": False}})
            r.raise_for_status()
            body = r.json()
            text = body["choices"][0]["message"]["content"]
            rec.update(response=text, usage=body.get("usage"), latency_s=round(time.monotonic() - t0, 3))
            out = parse_json(text)
            rec["parsed"] = out
            return out
        except Exception as e:
            rec.update(error=f"{type(e).__name__}: {str(e)[:300]}", latency_s=round(time.monotonic() - t0, 3))
            raise
        finally:
            self.calls.append(rec)
            if self.log_path:
                with open(self.log_path, "a") as fh:
                    fh.write(json.dumps(rec, default=str) + "\n")


# ---------------------------------------------------------------- strategies
class ClaimLease:
    """Default: unchanged behaviour of main (first capable robot claims; role-hint deferral)."""
    name, variant = "claim", "det"

    def __init__(self, rt, **opts):
        self.rt, self.opts = rt, opts
        self.roster: Dict[str, List[str]] = {}
        self.stats = {"messages": 0, "llm_calls": 0, "llm_errors": 0, "llm_invalid": 0, "claim_refused": 0, "stalls": 0,
                      "commits_ignored": 0, "disagreements": 0}

    # hooks called by the runtime
    def on_event(self, e: Dict[str, Any]):
        if e.get("kind") == "robot_online":
            self.roster[e.get("producer")] = list((e.get("payload") or {}).get("skills") or [])

    def recipient_for(self, kind: str, payload: Dict[str, Any]) -> Optional[str]:
        return None

    def on_ineligible(self, t: Dict[str, Any], k, gaps: List[str]):
        pass

    def on_claim_result(self, t: Dict[str, Any], token: Optional[str]):
        if not token:
            self.stats["claim_refused"] += 1

    def select(self, cands: List[Dict[str, Any]], now: float) -> Optional[Dict[str, Any]]:
        best = []
        for c in cands:
            if not c["preferred"] and now - c["first"] < c["k"].defer_s:
                continue
            best.append((0 if c["preferred"] else 1, float(c["t"].get("created_at") or 0), c["t"]))
        if not best:
            return None
        best.sort(key=lambda x: x[:2])
        return best[0][2]


class FixedAssignment(ClaimLease):
    """Static table kind -> robot, applied by producers as the offer's recipient (store-enforced addressing)."""
    name = "fixed"

    def __init__(self, rt, table: Optional[Dict[str, Optional[str]]] = None, **opts):
        super().__init__(rt, **opts)
        if table is None:
            raise ValueError("fixed allocation needs the deployment's static table (static_assignment())")
        self.table = dict(table)

    def recipient_for(self, kind, payload):
        return self.table.get(kind)


class _Deliberative(ClaimLease):
    """Shared machinery for discussion/negotiation: transcript reading, roster, commits, stall fallback."""

    def __init__(self, rt, variant: str = "det", llm=None, window_s: float = 5.0, commit_grace_s: float = 10.0, stall_s: float = 45.0,
                 counter_margin_s: float = 5.0, **opts):
        super().__init__(rt, **opts)
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}")
        if variant == "llm" and llm is None:
            raise ValueError("llm variant needs an llm (AllocLLM or a test double)")
        self.variant, self.llm = variant, llm
        self.window_s, self.commit_grace_s, self.stall_s, self.margin = window_s, commit_grace_s, stall_s, counter_margin_s
        self.decisions: Dict[str, Dict[str, Any]] = {}       # (task:version) -> my LLM decision (asked once)
        self.fallback_claims: set = set()
        self.open: Dict[str, float] = {}                     # (task:version) I have spoken on and that is undecided -> since

    @staticmethod
    def key(t) -> str:
        return f"{t['task_id']}:v{int(t.get('version') or 0)}"

    def transcript(self, t) -> List[Dict[str, Any]]:
        v = int(t.get("version") or 0)
        return [e for e in self.rt.log.history(t["task_id"]) if e.get("kind") in ALLOC_KINDS
                and int((e.get("payload") or {}).get("version", -1)) == v]

    def say(self, t, kind: str, payload: Dict[str, Any], suffix: str = "") -> bool:
        v = int(t.get("version") or 0)
        try:
            self.rt.log.publish(kind, self.rt.me, task_id=t["task_id"], payload={"version": v, **payload},
                                required_capabilities=list(t.get("required_capabilities") or []),
                                event_id=f"{t['task_id']}:{kind}:{self.rt.me}:v{v}{suffix}")
        except self.rt.log.Refused:
            return False
        self.stats["messages"] += 1
        return True

    def expected(self, t) -> set:
        req = set(t.get("required_capabilities") or [])
        return {r for r, sk in self.roster.items() if req <= set(sk)} | {self.rt.me}

    def my_estimate(self, c) -> Dict[str, Any]:
        return estimate(self.rt, c["k"], dict((c["t"].get("payload") or {}).get("params") or {}))

    def live_commit(self, tr, now) -> Optional[Dict[str, Any]]:
        """First commit whose committer is not overdue; overdue commits (no claim within commit_grace_s) are ignored."""
        for e in [x for x in tr if x["kind"] == "alloc_commit"]:
            if now - float(e.get("stamp") or now) <= self.commit_grace_s:
                return e
            self.stats["commits_ignored"] += 1
        return None

    def busy(self, t) -> set:
        """Robots that currently hold another claimed task in the shared ledger (they cannot start this one now)."""
        return {x.get("claimed_by") for x in self.rt.log.tasks(statuses=["claimed", "accepted", "in_progress"])
                if x.get("task_id") != t["task_id"] and x.get("claimed_by")}

    def engaged(self, now: float) -> bool:
        """True while this robot takes part in an undecided deliberation: it stays available instead of starting its
        standing duty (the runtime checks this before duty())."""
        return any(now - since < self.stall_s for since in self.open.values())

    def stalled(self, c, now) -> bool:
        return now - c["first"] >= self.stall_s

    def ask(self, kind: str, c, prompt: str, seed_offset: int) -> Optional[Dict[str, Any]]:
        k = f"{self.key(c['t'])}:{kind}"
        if k in self.decisions:
            return self.decisions[k]
        self.stats["llm_calls"] += 1
        try:
            out = self.llm.json(prompt, kind=kind, robot=self.rt.me, seed_offset=seed_offset)
        except Exception as e:
            self.stats["llm_errors"] += 1
            out = {"_error": f"{type(e).__name__}: {e}"}
        self.decisions[k] = out if isinstance(out, dict) else {"_error": "non-dict"}
        return self.decisions[k]

    def task_text(self, c) -> str:
        t, k = c["t"], c["k"]
        p = (t.get("payload") or {}).get("params") or {}
        return (f"Task {t['task_id']} (kind {t['payload']['kind']}): {k.description} Parameters: {json.dumps(p, sort_keys=True)}. "
                f"Required skills: {list(k.required_skills)}. Recipe: {[s.skill for s in k.recipe]}.")

    def select(self, cands, now):
        order = sorted(cands, key=lambda c: (float(c["t"].get("created_at") or 0), c["t"]["task_id"]))
        live = {self.key(c["t"]) for c in order}
        self.open = {k: v for k, v in self.open.items() if k in live}
        mine = [c for c in order if self._proposer(c)] + [c for c in order if not self._proposer(c)]
        for c in mine:
            got = self.decide(c, now)
            if got is not None:
                self.open.pop(self.key(c["t"]), None)
                return got
            tr = self.transcript(c["t"])
            if any(e["producer"] == self.rt.me for e in tr) and not any(e["kind"] == "alloc_commit" for e in tr):
                self.open.setdefault(self.key(c["t"]), now)
            else:
                self.open.pop(self.key(c["t"]), None)
        return None

    def _proposer(self, c) -> bool:
        return False

    def fallback(self, c, now, tr) -> Optional[Dict[str, Any]]:
        if self.stalled(c, now) and self.live_commit(tr, now) is None:
            if c["t"]["task_id"] not in self.fallback_claims:
                self.fallback_claims.add(c["t"]["task_id"]); self.stats["stalls"] += 1
                self.rt.note("alloc_stall_fallback", task=c["t"]["task_id"], strategy=self.name)
            return c["t"]
        return None

    def on_ineligible(self, t, k, gaps):
        self.say(t, "alloc_abstain", {"eligible": False, "gaps": gaps[:5]})


class Discussion(_Deliberative):
    name = "discussion"

    def decide(self, c, now):
        t, me = c["t"], self.rt.me
        tr = self.transcript(t)
        lc = self.live_commit(tr, now)
        if lc is not None:
            return t if lc["producer"] == me else None
        args = {e["producer"]: e for e in tr if e["kind"] in ("alloc_argument", "alloc_abstain")}
        if me not in args:
            est = self.my_estimate(c)
            self.say(t, "alloc_argument", {"eligible": True, "estimate": est, "resume": resume_summary(self.rt)})
            tr = self.transcript(t)
            args = {e["producer"]: e for e in tr if e["kind"] in ("alloc_argument", "alloc_abstain")}
        spoke = set(args)
        if not (self.expected(t) <= spoke or now - c["first"] >= self.window_s):
            return None
        busy = self.busy(t)
        cands = {r: e["payload"] for r, e in args.items() if e["kind"] == "alloc_argument" and e["payload"].get("eligible") and r not in busy}
        if not cands:
            return self.fallback(c, now, tr)
        if self.variant == "det":
            winner = min(cands, key=lambda r: (float(cands[r]["estimate"]["cost_s"]), r))
        else:
            silent = sorted(self.expected(t) - spoke)
            lines = [f"- {r}: {json.dumps({'resume': p['resume'], 'estimate': p['estimate']}, sort_keys=True)}" for r, p in sorted(cands.items())]
            prompt = (f"You are robot {me}, one of several robots that share a task log but have NO central coordinator. "
                      f"{self.task_text(c)}\nThe robots able to do it posted these resume-grounded arguments (estimate = expected seconds "
                      f"from each robot's own resume, skill durations and policy maturity; lower is faster; preferred = the site's role hint):\n"
                      + "\n".join(lines)
                      + (f"\nCapable robots that did not answer within the discussion window (busy or offline): {silent}." if silent else "")
                      + "\nChoose the ONE robot from the list above that should take this task so the team finishes its work soonest and safely. "
                        "Every robot reads the same arguments and decides independently; only the robot you name will take the task. "
                        'Reply with JSON only: {"robot": "<robot id from the list>", "reason": "<one sentence>"}')
            out = self.ask("discussion_choose", c, prompt, seed_offset=_stable(me)) or {}
            winner = out.get("robot")
            if winner not in cands:
                self.stats["llm_invalid"] += 1 if "_error" not in out else 0
                return self.fallback(c, now, tr)
        if winner != me:
            return self.fallback(c, now, tr)
        if not self.say(t, "alloc_commit", {"winner": me, "basis": sorted(e["id"] for e in args.values())}):
            return None
        tr2 = self.transcript(t)
        first = next((e for e in tr2 if e["kind"] == "alloc_commit"), None)
        if first is not None and first["producer"] != me:                 # someone committed first: honour it
            self.stats["disagreements"] += 1
            return None
        return t


class Negotiation(_Deliberative):
    name = "negotiation"

    def _proposer(self, c) -> bool:
        return any(e["kind"] == "alloc_propose" and e["producer"] == self.rt.me for e in self.transcript(c["t"]))

    def decide(self, c, now):
        t, me = c["t"], self.rt.me
        tr = self.transcript(t)
        lc = self.live_commit(tr, now)
        if lc is not None:
            return t if lc["producer"] == me else None
        busy = self.busy(t)
        props = [e for e in tr if e["kind"] == "alloc_propose" and e["producer"] not in busy]
        yields = [e for e in tr if e["kind"] == "alloc_yield"]
        if yields:
            y = yields[0]
            if (y.get("payload") or {}).get("to") == me:
                return t if self.say(t, "alloc_commit", {"winner": me, "via": "yield", "from": y["producer"]}) else None
            if now - float(y.get("stamp") or now) > self.commit_grace_s:       # the yielded-to robot never took it
                return self.fallback(c, now, tr)
            return None
        if not props:
            est = self.my_estimate(c)
            n = sum(1 for e in tr if e["kind"] == "alloc_propose" and e["producer"] == me)
            self.say(t, "alloc_propose", {"estimate": est, "resume": resume_summary(self.rt)}, suffix=f":{n}" if n else "")
            return None                                                           # counters get window_s to arrive
        prop = min(props, key=lambda e: (float(e["payload"]["estimate"]["cost_s"]), e["producer"]))
        counters = {e["producer"]: e for e in tr if e["kind"] == "alloc_counter" and e["producer"] not in busy}
        if prop["producer"] != me:
            if me in counters:
                return self.fallback(c, now, tr)
            mine = self.my_estimate(c)
            theirs = float(prop["payload"]["estimate"]["cost_s"])
            if self.variant == "det":
                go = mine["cost_s"] < theirs - self.margin
            else:
                prompt = (f"You are robot {me}. Robots share a task log with NO central coordinator and negotiate peer to peer. {self.task_text(c)}\n"
                          f"Robot {prop['producer']} proposed to take it: {json.dumps({'resume': prop['payload']['resume'], 'estimate': prop['payload']['estimate']}, sort_keys=True)}.\n"
                          f"Your own resume and estimate: {json.dumps({'resume': resume_summary(self.rt), 'estimate': mine}, sort_keys=True)}.\n"
                          "Estimates are expected seconds (lower is faster). Should you counter-offer to take the task instead? Counter only if the team "
                          'would clearly finish sooner with you. Reply with JSON only: {"counter": true or false, "reason": "<one sentence>"}')
                out = self.ask("negotiation_counter", c, prompt, seed_offset=_stable(me)) or {}
                if not isinstance(out.get("counter"), bool):
                    self.stats["llm_invalid"] += 1 if "_error" not in out else 0
                    go = False
                else:
                    go = out["counter"]
            if go:
                self.say(t, "alloc_counter", {"estimate": mine, "resume": resume_summary(self.rt), "against": prop["producer"]})
            return self.fallback(c, now, tr) if not go else None
        # I am the proposer: wait the counter window, then keep or yield
        if now - float(prop.get("stamp") or now) < self.window_s:
            return None
        if not counters:
            return t if self.say(t, "alloc_commit", {"winner": me, "via": "uncontested"}) else None
        best = min(counters, key=lambda r: (float(counters[r]["payload"]["estimate"]["cost_s"]), r))
        if self.variant == "det":
            decision, to = "yield", best
        else:
            lines = [f"- {r}: {json.dumps({'resume': e['payload']['resume'], 'estimate': e['payload']['estimate']}, sort_keys=True)}"
                     for r, e in sorted(counters.items())]
            prompt = (f"You are robot {me}. Robots share a task log with NO central coordinator and negotiate peer to peer. {self.task_text(c)}\n"
                      f"You proposed to take it with estimate {json.dumps(prop['payload']['estimate'], sort_keys=True)}. These robots counter-offered:\n"
                      + "\n".join(lines) + "\nEstimates are expected seconds (lower is faster). Keep the task, or yield it to one of the counter-offering robots? "
                      'Reply with JSON only: {"decision": "keep" or "yield", "to": "<robot id when yielding, else null>", "reason": "<one sentence>"}')
            out = self.ask("negotiation_resolve", c, prompt, seed_offset=_stable(me)) or {}
            decision, to = out.get("decision"), out.get("to")
            if decision not in ("keep", "yield") or (decision == "yield" and to not in counters):
                self.stats["llm_invalid"] += 1 if "_error" not in out else 0
                decision = "keep"
        if decision == "keep":
            return t if self.say(t, "alloc_commit", {"winner": me, "via": "kept", "counters": sorted(counters)}) else None
        self.say(t, "alloc_yield", {"to": to, "counters": sorted(counters)})
        return None


def _stable(s: str) -> int:
    return int(hashlib.sha256(s.encode()).hexdigest()[:6], 16) % 10000


def make_strategy(rt, allocation=None, **opts):
    """allocation: None/'claim' (default, main's behaviour) | 'fixed' | 'discussion' | 'negotiation' | a strategy instance."""
    if allocation is None or allocation == "claim":
        return ClaimLease(rt, **opts)
    if not isinstance(allocation, str):
        return allocation
    cls = {"fixed": FixedAssignment, "discussion": Discussion, "negotiation": Negotiation}.get(allocation)
    if cls is None:
        raise ValueError(f"unknown allocation {allocation!r}; choose from {STRATEGIES}")
    return cls(rt, **opts)
