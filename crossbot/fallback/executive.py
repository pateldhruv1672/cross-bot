"""S12 code-agent executive (MAESTRO-style) with KDLoop-style distillation and budget accounting.

docs/strategies/S12.md. The executive receives a TASK GOAL (handover kind: description, success atoms, world rules,
parameters), not a recipe, and writes one program against the robot's whitelisted API in the Code-as-Policies format
already used by the fallback (crossbot/fallback/codegen.py: same sandbox, same hierarchical helper generation, same
AST allowlist). The program runs through the robot's ActuatorGate. It is used ONLY by crossbot.runtime.executive in a
privileged_evaluation runtime with a privileged symbolic adapter (SymbolicSkillAPI refuses anything else); deployment
execution stays off.

KDLoop (Zhou et al., arXiv 2606.30111, Knowledge Distill Loop) interpretation used here, stated in S12.md:
  * search unit = the program for one (robot, task kind) signature, instead of an agent-architecture edit;
  * Think   = reuse the distilled program if memory holds a confirmed one (0 model calls), else generate (<= K=3 proposals
              per episode, counting regenerations after pre-actuation refusals and the rebuttal);
  * Critic  = refuse a proposal whose normalized AST hash was refuted before for the signature (one rebuttal round);
  * Experiment = run the program in the sandbox through the gate (one episode);
  * Distill = after the runtime's own memory verdict: confirmed program -> knowledge, refuted -> experience lesson
              with failure class; the open hypothesis is line-deleted from the queue;
  * Reflect = fires on a 3-episode heartbeat without confirmation or 3 consecutive refutations of one failure class
              (the paper's heartbeat-3 / axis-3 triggers); verdict 'exhausted' (3 same-class refutations, iteration cap,
              or 3 consecutive skips) stops spending on the signature;
  * budget  = model calls by phase, prompt/completion tokens, model seconds, episodes, commands, skips, iterations,
              recorded per episode (paper Table 6 analogue: episodes, output tokens, rollout and orchestration time).
"""
from __future__ import annotations
import ast, hashlib, json, os, time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .api import PrimitiveFailed
from .codegen import FGEN_EXAMPLES, JSON_RULE, _call_example, _code, fgen_prompt
from .robots.symbolic_skills import api_class_for
from .sandbox import BudgetExceeded, SandboxError, run_program, validate_program
from ..tasks import handover as H

EXECUTIVES = ("fixed_primitives", "code_agent", "code_agent_kdloop")
K_PROPOSALS = 3
REFLECT_HEARTBEAT = 3
SAME_CLASS_LIMIT = 3
MAX_ITERATIONS = 10
MAX_CONSECUTIVE_SKIPS = 3


# ------------------------------------------------------------------ metered model client
class MeteredVLM:
    """Wraps a model client used by the writer and records every call: phase, tokens, latency, temperature, seed.
    For an OpenAI-compatible endpoint it sends the request itself with an EXPLICIT temperature and seed (the server
    default temperature is 1.0) and reads usage; other clients (ScriptedVLM in tests) are delegated, tokens None."""

    def __init__(self, inner, temperature: float = 0.0, seed: int = 0, log_path: Optional[str] = None, max_tokens: int = 2048):
        self.inner, self.temperature, self.seed, self.max_tokens = inner, float(temperature), int(seed), max_tokens
        self.log_path = log_path
        self.calls: List[Dict[str, Any]] = []
        self.phase = "think"

    def json(self, prompt: str, images=None, kind: str = "") -> Dict[str, Any]:
        rec: Dict[str, Any] = {"phase": self.phase, "kind": kind, "temperature": self.temperature, "seed": self.seed,
                               "prompt_chars": len(prompt), "t": time.time()}
        t0 = time.monotonic()
        try:
            if hasattr(self.inner, "base_url") and hasattr(self.inner, "model"):
                out, usage = self._http(prompt)
                rec.update(model=self.inner.model, prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"))
            else:
                out = self.inner.json(prompt, images, kind=kind)
                rec.update(model=type(self.inner).__name__, prompt_tokens=None, completion_tokens=None)
            rec.update(ok=True, reply_chars=len(json.dumps(out)))
            return out
        except Exception as e:
            rec.update(ok=False, error=f"{type(e).__name__}: {str(e)[:300]}")
            raise
        finally:
            rec["latency_s"] = round(time.monotonic() - t0, 3)
            rec["prompt_sha"] = hashlib.sha256(prompt.encode()).hexdigest()[:16]
            self.calls.append(rec)
            if self.log_path:
                Path(self.log_path).parent.mkdir(parents=True, exist_ok=True)
                with open(self.log_path, "a") as fh:
                    fh.write(json.dumps(rec, default=str) + "\n")

    def _http(self, prompt: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        import requests
        from ..vlm import parse_json
        m = self.inner
        body = {"model": m.model, "messages": [{"role": "user", "content": prompt}], "max_tokens": self.max_tokens,
                "temperature": self.temperature, "seed": self.seed, "response_format": {"type": "json_object"},
                "chat_template_kwargs": {"enable_thinking": bool(getattr(m, "thinking", False))}}
        r = requests.post(m.base_url + "/chat/completions", timeout=getattr(m, "timeout", 120),
                          headers={"Authorization": "Bearer " + m.api_key} if m.api_key else {}, json=body)
        r.raise_for_status()
        j = r.json()
        return parse_json(j["choices"][0]["message"]["content"]), dict(j.get("usage") or {})

    def mark(self) -> int:
        return len(self.calls)

    def since(self, i: int) -> Dict[str, Any]:
        cs = self.calls[i:]
        tok = lambda k: (sum(c[k] for c in cs if c.get(k) is not None) if any(c.get(k) is not None for c in cs) else None)
        by = {}
        for c in cs:
            by[c["phase"]] = by.get(c["phase"], 0) + 1
        return {"llm_calls": len(cs), "llm_calls_by_phase": by, "prompt_tokens": tok("prompt_tokens"),
                "completion_tokens": tok("completion_tokens"), "llm_s": round(sum(c["latency_s"] for c in cs), 3),
                "llm_errors": sum(1 for c in cs if not c.get("ok"))}


# ------------------------------------------------------------------ prompt
def goal_text(atoms: Sequence[str], params: Dict[str, Any]) -> List[str]:
    """Success atoms with $param written as params['param'] (the program must use the variable, not the literal)."""
    out = []
    for a in atoms:
        out.append(H.VAR.sub(lambda m: f"params[{m.group(1)!r}]" if m.group(1) in params else m.group(0), a))
    return out


def _examples(prims: Sequence[str]) -> str:
    ex = []
    if {"pick", "place"} <= set(prims):
        ex.append("params = {'object': 'box_1', 'place': 'shelf_2'}\nobjects = ['box_1', 'shelf_2', 'table_1']\n"
                  "# goal: make all of these hold: on(params['object'], params['place'])\n"
                  "pick(params['object'])\nplace(params['object'], params['place'])")
    if {"navigate_to", "survey"} <= set(prims):
        ex.append("params = {'area': 'hall'}\nobjects = ['hall', 'door_1']\n"
                  "# goal: make all of these hold: inspected_by(params['area'], self)\n"
                  "navigate_to(params['area'])\nsurvey([params['area']])")
    if "press" in prims:
        ex.append("params = {'device': 'lamp_1'}\nobjects = ['lamp_1']\n"
                  "# goal: make all of these hold: state(params['device'], activated)\n"
                  "if not holds(params['device'], 'state', 'activated'):\n    press(params['device'])")
    return "\n\n".join(ex)


def exec_prompt(api, kind: str, spec, params: Dict[str, Any], objects: Sequence[str], rules: Sequence[str],
                known: Sequence[str], failure: str) -> str:
    prims = api.primitive_names()
    lines = [f"# Python task program for {api.robot_label} (code as policies, executive mode)",
             "from robot_api import " + ", ".join(prims), "from utils import " + ", ".join(api.utility_names()), "",
             "# API reference:"]
    lines += ["#   " + s for s in api.signatures()]
    lines += ["# Each skill call is ONE command through this robot's actuator gate. A call whose precondition does not",
              "# hold fails and stops the program; nothing is retried. 'self' in a precondition means this robot.",
              "# reach(self, x) for a mobile robot needs navigate_to (or carry) to x's place first.",
              "# World rules (the world applies them after every action):"]
    lines += ["#   " + r for r in rules] or ["#   (none)"]
    lines += ["# Allowed syntax ONLY: assignments, literals, direct API calls, subscripts, simple arithmetic, if/for/while.",
              "# NEVER emit imports, attributes (x.y), try/except/finally, raise, assert, with, class, lambda, or file/network I/O.",
              "# `params` holds the task parameters: refer to them as params['name'], never as copied literal names, so the",
              "# same program also works for another task of the same kind. `params` and `objects` are already defined:",
              "# never assign them. 'self' in holds()/where() means this robot.", ""]
    ex = _examples(prims)
    if ex:
        lines += [ex, ""]
    lines += [f"# task kind: {kind}: {(spec.description or '').strip()}"]
    if known:
        lines += ["# currently known: " + "; ".join(known[:30])]
    if failure:
        lines += [f"# note: {failure}"]
    lines += [f"params = {dict(params)!r}", f"objects = {list(objects)!r}",
              "# goal: make all of these hold: " + ", ".join(goal_text(spec.success, params))]
    return "\n".join(lines)


def program_hash(code: str) -> str:
    try:
        return hashlib.sha256(ast.dump(ast.parse(code)).encode()).hexdigest()[:16]
    except SyntaxError:
        return hashlib.sha256(code.encode()).hexdigest()[:16]


def failure_class(reason: str) -> str:
    r = (reason or "").lower()
    for key, cls in (("sandbox", "sandbox_refused"), ("not in the api", "sandbox_refused"), ("generation error", "generation_error"),
                     ("precondition", "precondition"), ("capability", "capability"), ("unknown entities", "unknown_entity"),
                     ("missing argument", "bad_call"), ("unknown argument", "bad_call"), ("takes ", "bad_call"),
                     ("execution disabled", "execution_blocked"), ("not verified", "goal_not_reached"),
                     ("success", "goal_not_reached"), ("budget", "budget")):
        if key in r:
            return cls
    return "other"


# ------------------------------------------------------------------ typed memory (KDLoop)
class KDLoopMemory:
    """Typed memory files (KDLoop's eleven typed files reduced to the load-bearing five), robot-local JSON/JSONL:
    knowledge.json (confirmed programs by signature), hypotheses.jsonl (open), experience.jsonl (closed lessons,
    confirmed and refuted), coverage.json (per signature counts, failure classes, reflect verdicts), budget.jsonl."""

    def __init__(self, root):
        self.root = Path(root); self.root.mkdir(parents=True, exist_ok=True)
        self.knowledge = self._load_json("knowledge.json", {})
        self.coverage = self._load_json("coverage.json", {})

    def _load_json(self, name, default):
        p = self.root / name
        return json.loads(p.read_text()) if p.exists() else default

    def _save(self):
        for name, obj in (("knowledge.json", self.knowledge), ("coverage.json", self.coverage)):
            tmp = self.root / (name + ".tmp")
            tmp.write_text(json.dumps(obj, indent=1, sort_keys=True)); os.replace(tmp, self.root / name)

    def _append(self, name, rec):
        with open(self.root / name, "a") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")

    def lines(self, name) -> List[Dict[str, Any]]:
        p = self.root / name
        return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []

    @staticmethod
    def sig(robot: str, kind: str) -> str:
        return f"{robot}/{kind}"

    def cov(self, sig: str) -> Dict[str, Any]:
        return self.coverage.setdefault(sig, {"episodes": 0, "confirmed": 0, "refuted": 0, "skips": 0, "consecutive_skips": 0,
                                              "since_confirmed": 0, "classes": {}, "recent": [], "reflect": [], "exhausted": None})

    def confirmed(self, sig: str) -> Optional[Dict[str, Any]]:
        return self.knowledge.get(sig)

    def refuted(self, sig: str) -> Dict[str, str]:
        return {l["program_hash"]: l["reason"] for l in self.lines("experience.jsonl") if l["sig"] == sig and l["verdict"] == "refuted"}

    def hypothesis(self, sig: str, phash: str, code: str):
        self._append("hypotheses.jsonl", {"sig": sig, "program_hash": phash, "code": code, "t": time.time(), "open": True})

    def distill(self, sig: str, phash: Optional[str], code: Optional[str], confirmed: bool, reason: str, budget: Dict[str, Any]) -> Dict[str, Any]:
        c = self.cov(sig)
        c["episodes"] += 1
        c["consecutive_skips"] = 0
        if phash:
            self._append("experience.jsonl", {"sig": sig, "program_hash": phash, "verdict": "confirmed" if confirmed else "refuted",
                                              "reason": reason[:300], "class": None if confirmed else failure_class(reason), "t": time.time()})
            hy = [h for h in self.lines("hypotheses.jsonl") if not (h["sig"] == sig and h["program_hash"] == phash)]   # line-delete
            (self.root / "hypotheses.jsonl").write_text("".join(json.dumps(h) + "\n" for h in hy))
        if confirmed:
            c["confirmed"] += 1; c["since_confirmed"] = 0; c["recent"] = []
            if code and sig not in self.knowledge:
                self.knowledge[sig] = {"program_hash": phash, "code": code, "confirmed_at_episode": c["episodes"], "t": time.time()}
        else:
            cls = failure_class(reason)
            c["refuted"] += 1; c["since_confirmed"] += 1
            c["classes"][cls] = c["classes"].get(cls, 0) + 1
            c["recent"] = (c["recent"] + [cls])[-SAME_CLASS_LIMIT:]
            if self.knowledge.get(sig, {}).get("program_hash") == phash:     # a distilled program failed again: demote it
                self.knowledge.pop(sig, None)
        self._append("budget.jsonl", dict(budget, sig=sig, confirmed=confirmed, t=time.time()))
        verdict = self.reflect(sig)
        self._save()
        return {"reflect": verdict}

    def skip(self, sig: str, reason: str, budget: Dict[str, Any]) -> Dict[str, Any]:
        c = self.cov(sig)
        c["skips"] += 1; c["consecutive_skips"] += 1
        self._append("budget.jsonl", dict(budget, sig=sig, skipped=reason, t=time.time()))
        verdict = self.reflect(sig, force=True)
        self._save()
        return {"reflect": verdict}

    def reflect(self, sig: str, force: bool = False) -> Optional[str]:
        """Triggered audit. heartbeat-3: every 3 episodes without a confirmation; axis-3: 3 consecutive refutations of
        one failure class; forced after a skip. Verdict 'exhausted' stops further spending on the signature."""
        c = self.cov(sig)
        same = len(c["recent"]) == SAME_CLASS_LIMIT and len(set(c["recent"])) == 1
        heartbeat = c["since_confirmed"] > 0 and c["since_confirmed"] % REFLECT_HEARTBEAT == 0
        if not (force or same or heartbeat):
            return None
        if self.knowledge.get(sig):
            verdict = "frontier-open"
        elif same:
            verdict = f"exhausted: {SAME_CLASS_LIMIT} consecutive refutations of class {c['recent'][-1]}"
        elif c["episodes"] >= MAX_ITERATIONS:
            verdict = f"exhausted: iteration cap {MAX_ITERATIONS} reached without a confirmed program"
        elif c["consecutive_skips"] >= MAX_CONSECUTIVE_SKIPS:
            verdict = f"exhausted: {MAX_CONSECUTIVE_SKIPS} consecutive skips (critic blocked every proposal)"
        else:
            verdict = "frontier-open"
        c["reflect"].append({"episode": c["episodes"], "trigger": "axis-3" if same else ("heartbeat-3" if heartbeat else "skip"),
                             "verdict": verdict})
        if verdict.startswith("exhausted"):
            c["exhausted"] = verdict
        return verdict


# ------------------------------------------------------------------ the executive
class CodeAgentExecutive:
    """run(ctx, kind, params, reason) follows the fallback result contract (status succeeded|failed|ambiguous|declined) so crossbot.runtime.RobotRuntime.run_fallback can host it unchanged. kdloop=True adds the typed memory."""

    def __init__(self, vlm: MeteredVLM, pack, caps: Sequence[str], kdloop: bool = False, memory_dir: Optional[str] = None,
                 max_steps: int = 20_000, max_wall_s: float = 120.0, max_fgen: int = 3):
        if kdloop and not memory_dir:
            raise ValueError("KDLoop needs a memory directory")
        self.vlm, self.pack, self.caps, self.kdloop = vlm, pack, list(caps), kdloop
        self.memory = KDLoopMemory(memory_dir) if kdloop else None
        self.max_steps, self.max_wall_s, self.max_fgen = max_steps, max_wall_s, max_fgen
        self.last: Dict[str, Any] = {}

    def _write(self, api, prompt: str) -> Dict[str, Any]:
        """LMP + LMPFGen with the executive prompt (same validation as crossbot.fallback.codegen.ProgramWriter)."""
        names = api.callable_names() + ["params"]
        code = _code(self.vlm.json(prompt + JSON_RULE, kind="exec_ui"))
        tree, _, undefined = validate_program(code, names)
        helpers, defined = [], []
        todo = [(u, _call_example(tree, u), 1) for u in sorted(undefined)]
        while todo:
            name, example, depth = todo.pop(0)
            if name in defined:
                continue
            if len(defined) >= self.max_fgen or depth > 2:
                raise SandboxError(f"program needs undefined function {name!r} beyond the helper budget")
            src = _code(self.vlm.json(fgen_prompt(api, name, example) + JSON_RULE, kind="exec_fgen"))
            t2, d2, u2 = validate_program(src, names + defined, allow_defs=True)
            if name not in d2 or any(not isinstance(n, ast.FunctionDef) for n in t2.body):
                raise SandboxError(f"helper for {name!r} must be exactly function definitions including {name}")
            helpers.append(src); defined += sorted(d2)
            todo += [(u, _call_example(t2, u), depth + 1) for u in sorted(u2 - set(defined))]
        full = "\n\n".join(helpers + [code])
        validate_program(full, names, allow_defs=bool(helpers))
        return {"code": full, "allow_defs": bool(helpers)}

    def _context(self, ctx, kind, params) -> Tuple[List[str], List[str], List[str]]:
        rules = [f"{r.name}: if {' and '.join(r.if_)} then {' and '.join(r.then)}" for r in (self.pack.rules or [])]
        refs = {v for v in params.values() if isinstance(v, str)}
        known = []
        g = getattr(getattr(ctx, "canvas", None), "g", None)
        if g is not None:
            for e in sorted(refs):
                for pred in ("on", "inside", "held_by", "contents", "state", "sitting_at", "door_state"):
                    try:
                        cur = g.current(e, pred)
                    except Exception:
                        cur = None
                    if cur is not None:
                        known.append(f"{pred}({e}, {cur.obj})")
        objects = sorted(refs | set(getattr(ctx, "concepts", None) or []))
        return rules, known, objects

    def run(self, ctx, kind: str, params: Dict[str, Any], reason=None) -> Dict[str, Any]:
        t0 = time.monotonic()
        robot = getattr(ctx, "robot", "?")
        params = {k: v for k, v in (params or {}).items() if isinstance(v, (str, int, float, list))}
        sig = KDLoopMemory.sig(robot, kind)
        mark = self.vlm.mark()
        base = {"robot": robot, "skill": kind, "executive": "code_agent_kdloop" if self.kdloop else "code_agent", "params": params,
                "evidence": [], "commands": [], "programs": [], "sig": sig}
        if kind not in (self.pack.handovers or {}):
            return self._out(base, "declined", f"unknown task kind {kind!r}", t0, mark)
        spec = self.pack.handovers[kind]
        if self.kdloop and self.memory.cov(sig).get("exhausted"):
            return self._out(base, "declined", "KDLoop reflect verdict: " + self.memory.cov(sig)["exhausted"], t0, mark)
        api = api_class_for(robot, ctx.catalog, self.caps)(ctx)
        if api.blocked:
            return self._out(base, "declined", api.blocked, t0, mark)
        rules, known, objects = self._context(ctx, kind, params)
        refuted = self.memory.refuted(sig) if self.kdloop else {}
        stored = self.memory.confirmed(sig) if self.kdloop else None
        failure, proposals, critic_blocks = "", 0, 0
        while proposals < K_PROPOSALS:
            prog: Dict[str, Any] = {"proposal": proposals}
            if stored and proposals == 0:
                code, allow_defs, source = stored["code"], "def " in stored["code"], "distilled"
            else:
                self.vlm.phase = "think" if critic_blocks == 0 else "critic_rebuttal"
                try:
                    gen = self._write(api, exec_prompt(api, kind, spec, params, objects, rules, known, failure))
                except (SandboxError, BudgetExceeded) as e:
                    proposals += 1; failure = f"previous program was refused: {e}"
                    base["programs"].append(dict(prog, error=f"sandbox: {e}")); continue
                except Exception as e:
                    proposals += 1; failure = f"generation error: {type(e).__name__}"
                    base["programs"].append(dict(prog, error=f"generation error: {type(e).__name__}: {str(e)[:200]}")); continue
                code, allow_defs, source = gen["code"], gen["allow_defs"], "generated"
            phash = program_hash(code)
            prog.update(code=code, program_hash=phash, source=source)
            proposals += 1
            if self.kdloop and source == "generated" and phash in refuted:          # Critic
                critic_blocks += 1
                prog["critic"] = f"blocked: identical to a refuted program ({refuted[phash][:160]})"
                base["programs"].append(prog)
                if critic_blocks > 1:
                    break                                                             # one rebuttal round only
                failure = f"a previous program identical to your last one was refuted: {refuted[phash][:200]}; write a different program"
                continue
            if self.kdloop and source == "generated":
                self.memory.hypothesis(sig, phash, code)
            try:
                run = run_program(code, api.exported(), self.max_steps, self.max_wall_s, variables={"params": params}, allow_defs=allow_defs)
                prog.update(steps=run["steps"], wall_s=run["wall_s"], trace=api.trace)
            except PrimitiveFailed as e:
                prog.update(error=str(e), trace=api.trace, actuated=e.actuated or api.actuated)
                base["programs"].append(prog); base["commands"] += api.commands; base["evidence"] += api.evidence
                if e.actuated or api.actuated:
                    return self._out(base, "ambiguous", f"primitive failed after actuation: {e}", t0, mark, prog)
                failure = f"previous program stopped before acting: {e}"
                stored = None; continue
            except (SandboxError, BudgetExceeded) as e:
                prog.update(error=f"sandbox: {e}", trace=api.trace)
                base["programs"].append(prog); base["commands"] += api.commands
                if api.actuated:
                    return self._out(base, "ambiguous", f"program stopped after actuation: {e}", t0, mark, prog)
                failure = f"previous program was refused: {e}"
                stored = None; continue
            base["programs"].append(prog); base["commands"] += api.commands; base["evidence"] += api.evidence
            try:
                g = api.goal_status(H.subst(list(spec.success), params))
            except PrimitiveFailed as e:
                g = {"verified": False, "rows": [], "error": str(e)}
            prog["goal_check"] = g
            if g.get("verified"):
                return self._out(base, "succeeded", "program completed; goal atoms hold in this robot's fresh observation", t0, mark, prog)
            return self._out(base, "ambiguous", "program completed but the goal is not confirmed by this robot's fresh observation", t0, mark, prog)
        last = base["programs"][-1] if base["programs"] else {}
        skipped = bool(last.get("critic"))
        return self._out(base, "failed", last.get("critic") or last.get("error") or "no runnable program", t0, mark, last, skipped=skipped)

    def _out(self, base, status, reason, t0, mark, prog=None, skipped=False):
        prog = prog or {}
        budget = dict(self.vlm.since(mark), proposals=len(base["programs"]), commands=len(base["commands"]),
                      executive_s=round(time.monotonic() - t0, 3), source=prog.get("source"),
                      critic_blocks=sum(1 for p in base["programs"] if p.get("critic")))
        out = dict(base, status=status, reason=reason, program_id=prog.get("program_hash"), program_hash=prog.get("program_hash"),
                   code=prog.get("code"), budget=budget, skipped=skipped, wall_s=budget["executive_s"])
        out["evidence"] = list(dict.fromkeys(out["evidence"]))
        self.last = out
        return out

    def distill(self, result: Dict[str, Any], confirmed: bool, reason: str) -> Optional[Dict[str, Any]]:
        """Called by the runtime with ITS memory verdict (success atoms in shared memory), not the program's self-report."""
        if not self.kdloop:
            return None
        sig = result.get("sig")
        if result.get("skipped") or (result.get("status") == "declined" and not result.get("program_hash")):
            return self.memory.skip(sig, reason, result.get("budget", {})) if result.get("skipped") else None
        return self.memory.distill(sig, result.get("program_hash"), result.get("code"), confirmed, reason, result.get("budget", {}))
