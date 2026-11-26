"""Goal-level task planning by the robot's own reasoning model (Cosmos-Reason2 on the shared vLLM server).

The handover kind says WHAT must become true (success atoms, preconditions, parameters, a one-line goal); it carries no
recipe. The robot that claimed the task asks its reasoning model for the sequence of its own skills that achieves the
goal, from: the skill catalog (description, preconditions, effects), the world rules of the environment pack (e.g. what
brewing needs), its own embodiment (per-arm reach computed from its resume and the entity positions in memory), the
current shared memory, and what it has executed so far with each result. It executes ONE step, observes, and asks
again (closed-loop replanning), until the model says the goal holds and the runtime verifies the success atoms in
memory. Nothing in this module names a task-specific step; the model's plans are journalled as the evidence.
"""
from __future__ import annotations

import json
import math
import os
import re
import time
import urllib.request
from typing import Any, Dict, List, Optional, Sequence, Tuple

COSMOS_URL = os.environ.get("CROSSBOT_PLANNER_URL", "http://127.0.0.1:8001/v1")
COSMOS_MODEL = os.environ.get("CROSSBOT_PLANNER_MODEL", "cosmos-reason2-8b")


def _key() -> str:
    for f in ("~/.config/crossbot/vllm.env", "~/.crossbot/vllm.env"):
        p = os.path.expanduser(f)
        if os.path.exists(p):
            for line in open(p, encoding="utf-8").read().splitlines():
                k, _, v = line.partition("=")
                if "KEY" in k.upper() and v.strip():
                    return v.strip().strip('"')
    return os.environ.get("VLLM_API_KEY", "")


class CosmosClient:
    """Minimal OpenAI-compatible chat client; vLLM's reasoning parser may put the whole answer in 'reasoning'."""

    def __init__(self, url: str = COSMOS_URL, model: str = COSMOS_MODEL, timeout_s: float = float(os.environ.get("CROSSBOT_PLANNER_TIMEOUT_S", 300)),
                 max_tokens: int = int(os.environ.get("CROSSBOT_PLANNER_MAX_TOKENS", 6000))):
        self.url, self.model, self.timeout_s, self.max_tokens, self.key = url.rstrip("/"), model, timeout_s, max_tokens, _key()
        self.calls: List[Dict[str, Any]] = []

    def ask(self, prompt: str) -> Tuple[str, float]:
        body = {"model": self.model, "temperature": 0, "messages": [{"role": "user", "content": prompt}]}
        if self.max_tokens:                     # None = no max_tokens field (planner opt-out; vision callers keep the default)
            body["max_tokens"] = self.max_tokens
        if os.environ.get("CROSSBOT_PLANNER_THINKING", "on").lower() == "off":   # answer directly (reasoning goes in the JSON)
            body["chat_template_kwargs"] = {"enable_thinking": False}
        req = urllib.request.Request(self.url + "/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Authorization": "Bearer " + self.key, "Content-Type": "application/json"})
        t = time.time()
        resp = urllib.request.urlopen(req, timeout=self.timeout_s) if self.timeout_s else urllib.request.urlopen(req)   # None = no timeout
        m = json.load(resp)["choices"][0]["message"]
        txt = "\n".join(str(m.get(k) or "") for k in ("reasoning_content", "reasoning", "content"))
        dt = time.time() - t
        self.calls.append({"s": round(dt, 2), "chars": len(txt)})
        return txt, dt


def parse_plan(txt: str) -> Optional[Dict[str, Any]]:
    """Last JSON object in the reply that has a 'plan' key."""
    best = None
    for m in re.finditer(r"\{", txt):
        depth = 0
        for j in range(m.start(), len(txt)):
            ch = txt[j]
            depth += ch == "{"; depth -= ch == "}"
            if depth == 0:
                try:
                    o = json.loads(txt[m.start():j + 1])
                    if isinstance(o, dict) and "plan" in o:
                        best = o
                except Exception:
                    pass
                break
    return best


def _fmt_atom(a: str) -> str:
    return a.replace("$", "")


def skills_text(catalog, caps: Sequence[str]) -> str:
    out = []
    for name in caps:
        s = catalog.get(name)
        if s is None:
            continue
        ps = ", ".join(f"{k}: {v}" for k, v in (s.params or {}).items())
        pre = "; ".join(str(c) for c in (s.pre or [])) or "none"
        eff = "; ".join(str(c) for c in (s.effects or [])) or "none"
        out.append(f"- {name}({ps}): {s.description}. Needs: {pre}. Results: {eff}.")
    return "\n".join(out)


def _pos(g, eid):
    if not eid:
        return None
    try:
        est = g.poses.get(g.canonical(eid)) if hasattr(g, "canonical") else g.poses.get(eid)
        if est is not None and getattr(est, "position", None) is not None:
            return tuple(float(v) for v in est.position)
    except Exception:
        pass
    return None


def _prior_pos(pri, eid, depth=0):
    e = pri.get(eid) if pri else None
    if e is None or depth > 3:
        return None
    if e.get("parent"):
        p = _prior_pos(pri, e["parent"], depth + 1)
        off = e.get("offset") or (0.0, 0.0, 0.0)
        return None if p is None else tuple(float(a) + float(b) for a, b in zip(p, off))
    return tuple(float(v) for v in (e.get("place_point") or e.get("pos") or ())) or None


def entity_point(g, pri, eid, depth=0):
    """Where an entity is, for reach: a measured pose in memory first; an object resting on a support (current fact
    on(x, s) in memory) is at the support; otherwise the environment map prior (place point for fixtures)."""
    p = _pos(g, eid)
    if p is not None and len(p) >= 2:
        return p
    if depth < 3:
        for f in getattr(g, "facts", {}).values():
            if f.subject == eid and f.predicate == "on" and getattr(f, "valid_to", None) is None and isinstance(f.obj, str):
                q = entity_point(g, pri, f.obj, depth + 1)
                if q is not None:
                    return q
    return _prior_pos(pri, eid)


def reach_table(robot: str, resume, pack, g, entities: Sequence[str]) -> str:
    """Per-arm reach for a fixed-base robot, from its resume (arm mounts, reach) and entity positions (memory, else the
    pack's map priors). Mobile robots: a note that they must go near a target first."""
    if getattr(resume, "mobile", False):
        return f"{robot} is mobile: it must be near a target (navigate_to/carry) before it can pick, place or press there."
    try:
        pri = {e["id"] if isinstance(e, dict) else e.id: (e if isinstance(e, dict) else e.__dict__) for e in pack.load_priors().entities}
    except Exception:
        pri = {}
    dep = (getattr(pack, "deployment", None) or {}).get(robot)
    mount = (dep or {}).get("mount") if isinstance(dep, dict) else getattr(dep, "mount", None)
    mp = entity_point(g, pri, mount) if mount else None
    arms = list(getattr(getattr(resume, "manipulation", None), "arms", None) or [])
    if mp is None or not arms:
        return f"{robot}: no arm geometry available."
    yaw = math.radians(float((pri.get(mount) or {}).get("yaw_deg") or 0.0))
    top = mp[2] if len(mp) > 2 else 0.0
    rows = []
    for a in arms:
        x, y, z = a.mount_xyz
        b = (mp[0] + x * math.cos(yaw) - y * math.sin(yaw), mp[1] + x * math.sin(yaw) + y * math.cos(yaw), top + z)
        reach_ok, far = [], []
        for e in entities:
            if e == mount or e == robot:
                continue
            p = entity_point(g, pri, e)
            if p is None:
                continue
            d = math.dist(b, p) if len(p) >= 3 else math.dist(b[:2], p[:2])
            if d > 3.0:
                continue                              # far away things are not part of this station
            (reach_ok if d <= a.reach_m + 0.03 else far).append(f"{e} ({d:.2f} m)")
        rows.append(f"- arm '{a.id}' (reach {a.reach_m:.2f} m) can reach: {', '.join(reach_ok) or 'nothing listed'}; "
                    f"cannot reach: {', '.join(far) or 'none'}")
    return (f"{robot} is a fixed station with {len(arms)} arms (distances from each arm base, current positions). Each pick and each place is done by ONE arm, "
            f"and an arm can only pick or place at entities it can reach; an arm holding an object cannot pass it directly to the other arm in the air.\n"
            + "\n".join(rows))


def facts_text(g, max_n: int = 160) -> str:
    rows = []
    for f in getattr(g, "facts", {}).values():
        if getattr(f, "valid_to", None) is not None:
            continue
        rows.append(f"{f.predicate}({f.subject}, {f.obj})")
    rows = sorted(set(rows))
    return "\n".join(rows[:max_n]) + (f"\n... ({len(rows) - max_n} more)" if len(rows) > max_n else "")


def build_prompt(robot: str, kind: str, spec, env: Dict[str, Any], skills: str, rules: str, embodiment: str, facts: str,
                 history: List[Dict[str, Any]], feedback: str = "") -> str:
    subst = lambda a: re.sub(r"\$(\w+)", lambda m: str(env.get(m.group(1), m.group(0))), a)
    success = "; ".join(subst(a) for a in spec.success) or "none given"
    pre = "; ".join(subst(a) for a in (spec.preconditions or [])) or "none"
    hist = "\n".join(f"{i + 1}. {h['skill']}({json.dumps(h['params'])}) -> {'OK' if h['ok'] else 'FAILED: ' + str(h.get('why'))[:200]}"
                     for i, h in enumerate(history)) or "nothing yet"
    return f"""You are the task planner of the robot '{robot}'. You decide which of YOUR OWN skills to run, in which order, with which arguments, to make a goal true. Reason about the physics and the robot's body; do not assume a fixed procedure.

TASK '{kind}': {spec.description}
Parameters: {json.dumps(env)}
GOAL (must all be true at the end): {success}
Already checked before you started: {pre}

HOW THE WORLD WORKS (environment rules: when the conditions hold, the result becomes true):
{rules}

YOUR BODY:
{embodiment}

YOUR SKILLS (only these exist; arguments must be entity ids from memory):
{skills}

CURRENT SHARED MEMORY (facts):
{facts}

WHAT YOU HAVE EXECUTED SO FAR (with results):
{hist}
{('NOTE: ' + feedback) if feedback else ''}
Plan the remaining steps from the CURRENT state. Each step must be possible when it runs: check its needs against the memory and the effects of your earlier steps (for example, an object must be held before it can be placed, and each arm can only work where it reaches). If the goal already holds, return an empty plan.
Answer with ONLY this JSON (no other text after it):
{{"reasoning": "<2-4 sentences: why this order>", "plan": [{{"skill": "<skill>", "params": {{"<param>": "<entity id>"}}, "arm": "<arm id or null>", "why": "<short>"}}], "goal_holds": <true|false>}}"""


def rules_text(pack) -> str:
    """The pack's declared rules as plain text (not pre-evaluated). A rule's trigger and note are shown when declared."""
    out = []
    for r in getattr(pack, "rules", []) or []:
        d = r if isinstance(r, dict) else r.__dict__
        line = f"- {d.get('name')}: if {' and '.join(d.get('if') or d.get('if_') or [])} then {' and '.join(d.get('then') or [])}"
        if d.get("trigger"):
            line += f" (fires only in the step that makes {d['trigger']} true)"
        if d.get("note"):
            line += f". Note: {d['note']}"
        out.append(line)
    return "\n".join(out) or "none given"


def validate_step(step: Dict[str, Any], catalog, caps: Sequence[str], known: set) -> Optional[str]:
    sk = step.get("skill")
    if sk not in caps:
        return f"skill {sk!r} is not one of this robot's skills {list(caps)}"
    spec = catalog.get(sk)
    params = step.get("params") or {}
    want = set((spec.params or {}).keys())
    opt = dict(getattr(spec, "optional", None) or {})
    if not want <= set(params) or not set(params) <= want | set(opt):
        extra = f" (optional: {sorted(opt)})" if opt else ""
        return f"{sk} takes parameters {sorted(want)}{extra}, got {sorted(params)}"
    for k, v in params.items():
        kinds = str(spec.params.get(k) or opt.get(k))
        vals = v if isinstance(v, list) else [v]
        if kinds in ("entity", "object", "device", "robot", "entity_list"):
            bad = [x for x in vals if not isinstance(x, str) or x not in known]
            if bad:
                return f"{sk}: {k}={bad} is not an entity in memory"
    return None
