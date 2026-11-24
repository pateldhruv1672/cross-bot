"""Orchestration agent. The paper uses Codex (GPT-5.5) as a coding agent; this baseline uses an open model behind an
OpenAI-compatible endpoint (default Cosmos-Reason2-8B on the Spark, crossbot-cosmos :8001; DEVIATIONS.md D-AGENT-1).
The paper does not publish its prompts; the prompts below are ours, written from the paper's description of what the
agent receives (instruction, policy cards, understanding outputs, execution log) and decides (decomposition, policy
assignment, post-execution reassessment, evolution actions). Every reply must be one JSON object; invalid replies are
logged and the deterministic routing code decides instead.

ScriptedAgent is the deterministic no-LLM variant (tests, CPU smoke, and an explicit ablation); results with it are
labelled agent=scripted.
"""
from __future__ import annotations
import json, re, time
from typing import Any, Dict, List, Optional, Sequence

SYSTEM = ("You are the orchestration agent of a robot harness that wraps several independently trained robot policies "
          "as skills. You decompose long-horizon instructions into subtasks, assign each subtask to the policy most "
          "likely to complete it in the CURRENT context, and revise decisions from execution evidence. Evidence from "
          "understanding skills is NOT a calibrated success probability; weigh it with the policy cards and the log. "
          "Reply with exactly one JSON object and nothing else after your reasoning.")

DECOMPOSE = """Instruction: {instruction}

Subtask vocabulary available in this environment (use these exact strings; a subtask may need a specific policy):
{vocab}

Policy cards:
{cards}

Current context (understanding skills):
{context}

Relevant execution log (most recent last):
{log}

Return JSON: {{"subtasks": [{{"subtask": "<exact string from the vocabulary>", "policy": "<policy name>", "why": "<short>"}}, ...]}}
Order the subtasks so their preconditions hold. Only assign a policy whose card lists the subtask (or '*')."""

ROUTE = """Next subtask: {subtask}
Planned policy: {planned}
Candidate policies and their evidence (visual/semantic similarity to each policy's successful memory, state
compatibility with its memory-supported region, observation quality, pose stability):
{evidence}

Card statistics for this subtask: {stats}
Recent log: {log}

Return JSON: {{"policy": "<one candidate name>", "why": "<short>"}}"""

REASSESS = """Subtask: {subtask}  executed by policy {policy}.
Execution feedback: {feedback}
Evidence after execution: {evidence}
Attempts so far on this subtask: {attempts}; alternative policies: {alternatives}
Remaining plan: {remaining}

Decide the next step. Return JSON: {{"decision": "continue" | "retry" | "reroute" | "replan" | "abort",
"policy": "<policy for retry/reroute, optional>", "why": "<short>"}}"""

EVOLVE = """Persistent failures were observed. Evidence retrieved from the execution log:
{evidence}

Tunable parameters (choose a DIRECTION per parameter; a separate tuner maps it to the next grid value):
{tunables}

Policy cards (capabilities, reliable/failure contexts):
{cards}

Current routing code (Python; defines route(ctx) -> policy name or None):
```python
{routing_code}
```

Return JSON: {{"param_updates": [{{"target": "harness" | "policy:<name>", "param": "<name>", "direction": "increase" | "decrease" | "retain"}}],
"card_updates": [{{"policy": "<name>", "subtask": "<subtask>", "outcome": "reliable" | "fails", "context": "<objects/scene/conditions>"}}],
"routing_code": "<full replacement source or empty string>", "why": "<short>"}}"""


def extract_json(text: str) -> Dict[str, Any]:
    """The JSON object that ends LAST in the text (models may print reasoning or examples first); among objects ending
    at the same place the outermost wins, so a list of items inside the answer object is not mistaken for the answer."""
    best, best_key = None, None
    for m in re.finditer(r"\{", text):
        depth, instr, esc = 0, False, False
        for j in range(m.start(), len(text)):
            ch = text[j]
            if instr:
                esc = (ch == "\\") and not esc
                if ch == '"' and not esc:
                    instr = False
                continue
            if ch == '"':
                instr = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[m.start():j + 1])
                        key = (j, -m.start())
                        if best_key is None or key > best_key:
                            best, best_key = obj, key
                    except Exception:
                        pass
                    break
    if best is None:
        raise ValueError("no JSON object in reply: " + text[:200])
    return best


class LLMClient:
    """OpenAI-compatible chat client; reads the Cosmos/vLLM key the same way crossbot.cosmos does."""
    def __init__(self, base_url: Optional[str] = None, model: Optional[str] = None, api_key: Optional[str] = None,
                 max_tokens: int = 2500, temperature: float = 0.2, timeout: float = 300, reasoning_suffix: bool = True):
        from crossbot.cosmos import CosmosReasoner
        self.r = CosmosReasoner(base_url=base_url, api_key=api_key, model=model, timeout=timeout, max_tokens=max_tokens,
                                temperature=temperature)
        self.reasoning_suffix = reasoning_suffix
        self.calls: List[Dict[str, Any]] = []

    def __call__(self, prompt: str, images: Optional[List[str]] = None) -> Dict[str, Any]:
        t0 = time.time()
        rep = self.r.ask(SYSTEM + "\n\n" + prompt, images=images, reasoning=self.reasoning_suffix)
        rec = {"latency_s": round(time.time() - t0, 2), "finish": rep.finish_reason, "usage": rep.usage}
        self.calls.append(rec)
        return {"answer": rep.answer, "reasoning": rep.reasoning, **rec}


def _yaml_cards(cards) -> str:
    return "\n---\n".join(c.to_prompt() for c in cards.values())


def _short(x, n=1500) -> str:
    s = json.dumps(x, default=str) if not isinstance(x, str) else x
    return s if len(s) <= n else s[:n] + " ...[truncated]"


class LLMAgent:
    kind = "llm"

    def __init__(self, client, log, max_log: int = 12):
        self.client, self.log, self.max_log = client, log, max_log

    def _ask(self, kind: str, prompt: str) -> Optional[Dict[str, Any]]:
        try:
            rep = self.client(prompt)
            out = extract_json(rep["answer"] or rep.get("reasoning", ""))
            self.log.append("agent_call", call=kind, ok=True, latency_s=rep.get("latency_s"), reply=out,
                            reasoning=(rep.get("reasoning") or "")[-1500:])
            return out
        except Exception as e:
            self.log.append("agent_call", call=kind, ok=False, error=repr(e)[:500])
            return None

    def _log_tail(self):
        return _short([{k: e.get(k) for k in ("kind", "subtask", "policy", "ok", "decision", "reason") if k in e}
                       for e in self.log.query(last=self.max_log)], 2500)

    def decompose(self, instruction, vocab, cards, context) -> Optional[List[Dict[str, Any]]]:
        out = self._ask("decompose", DECOMPOSE.format(instruction=instruction, vocab=_short(vocab, 3000), cards=_yaml_cards(cards),
                                                       context=_short(context, 3000), log=self._log_tail()))
        if not isinstance(out, dict):
            return None
        plan = out.get("subtasks") or out.get("plan")
        return plan if isinstance(plan, list) else None        # a lone item is not a plan: caller falls back

    def route(self, subtask, planned, evidence, stats) -> Optional[str]:
        out = self._ask("route", ROUTE.format(subtask=subtask, planned=planned, evidence=_short(evidence, 4000),
                                              stats=_short(stats, 800), log=self._log_tail()))
        return out.get("policy") if isinstance(out, dict) else None

    def reassess(self, subtask, policy, feedback, evidence, attempts, alternatives, remaining) -> Optional[Dict[str, Any]]:
        return self._ask("reassess", REASSESS.format(subtask=subtask, policy=policy, feedback=_short(feedback, 1500),
                                                     evidence=_short(evidence, 2500), attempts=attempts,
                                                     alternatives=alternatives, remaining=_short(remaining, 800)))

    def evolve(self, evidence, tunables, cards, routing_code) -> Optional[Dict[str, Any]]:
        return self._ask("evolve", EVOLVE.format(evidence=_short(evidence, 5000), tunables=_short(tunables, 2000),
                                                 cards=_yaml_cards(cards), routing_code=routing_code))


class ScriptedAgent:
    """Deterministic agent: vocabulary order as the plan, routing code for assignment, retry-then-reroute."""
    kind = "scripted"

    def __init__(self, log, max_retries: int = 1):
        self.log, self.max_retries = log, max_retries

    def decompose(self, instruction, vocab, cards, context):
        out = []
        for v in vocab:
            cands = [c.name for c in cards.values() if c.can(v["subtask"])]
            out.append({"subtask": v["subtask"], "policy": v.get("policy") or (cands[0] if cands else None), "why": "scripted"})
        return out

    def route(self, subtask, planned, evidence, stats):
        return None                       # defer to routing code

    def reassess(self, subtask, policy, feedback, evidence, attempts, alternatives, remaining):
        if feedback.get("ok"):
            return {"decision": "continue", "why": "scripted"}
        if attempts <= self.max_retries:
            return {"decision": "retry", "policy": policy, "why": "scripted retry"}
        if alternatives:
            return {"decision": "reroute", "policy": alternatives[0], "why": "scripted reroute"}
        return {"decision": "abort", "why": "scripted: no alternative"}

    def evolve(self, evidence, tunables, cards, routing_code):
        """Scripted evolution: lower the bridge score threshold and raise retrieval count after repeated failures."""
        ups = []
        if "theta_init" in tunables.get("harness", {}):
            ups.append({"target": "harness", "param": "theta_init", "direction": "decrease"})
        if "k_vis" in tunables.get("harness", {}):
            ups.append({"target": "harness", "param": "k_vis", "direction": "increase"})
        return {"param_updates": ups, "card_updates": [], "routing_code": "", "why": "scripted"}


def make_agent(cfg: Dict[str, Any], log):
    kind = cfg.get("kind", "llm")
    if kind == "scripted":
        return ScriptedAgent(log, int(cfg.get("max_retries", 1)))
    client = LLMClient(cfg.get("base_url"), cfg.get("model"), None, int(cfg.get("max_tokens", 2500)),
                       float(cfg.get("temperature", 0.2)), float(cfg.get("timeout", 300)), bool(cfg.get("reasoning_suffix", True)))
    return LLMAgent(client, log, int(cfg.get("max_log", 12)))
