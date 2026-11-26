"""Qwen planner client: the ONE reasoning model per robot (Qwen3.5-35B-A3B-FP8 on the Spark, vLLM docker crossbot-qwen35,
OpenAI-compatible at 127.0.0.1:8002; laptop over the ssh tunnel 127.0.0.1:8002). Thinking ON with the model card's thinking
sampling (the earlier thinking-on failures were greedy decoding loops, not thinking itself). Reuses crossbot.runtime.task_planner (client, JSON parsing,
skill/rule/reach/fact rendering) so the goal-planning prompt stays one implementation."""
from __future__ import annotations
import json, os, re
from typing import Any, Dict, Optional, Tuple

from ....runtime import task_planner as TPL

QWEN_URL = os.environ.get("CROSSBOT_QWEN_URL", "http://127.0.0.1:8002/v1")
QWEN_MODEL = os.environ.get("CROSSBOT_QWEN_MODEL", "qwen3.5-35b-a3b")

# Opt-in hosted provider for single, explicitly launched trials. Default "local" = the Spark vLLM path above, unchanged.
# "openrouter": the same model card and the same request (thinking ON, thinking sampling, per-call seed, JSON-schema answer,
# streamed, no max_tokens, no HTTP timeout) sent to OpenRouter. The key is read ONLY from the process environment
# (OPENROUTER_API_KEY, injected per run by the launcher) and is never written to meta, logs or files. Routing requires
# providers that honour every parameter sent (require_parameters) and FP8 weights like the local server, with no provider
# fallback. Every failure raises and latches the planner off for the rest of the process: no free-text fallback, no retry.
PROVIDER = os.environ.get("CROSSBOT_PLANNER_PROVIDER", "local").strip().lower()
OPENROUTER_URL = "https://openrouter.ai/api/v1"
OPENROUTER_MODEL = "qwen/qwen3.5-35b-a3b"
OPENROUTER_ROUTING = {"only": ["deepinfra"], "quantizations": ["fp8"], "require_parameters": True, "allow_fallbacks": False}


# Qwen3.5-35B-A3B model card, thinking mode: never greedy (greedy decoding in thinking mode loops; 2026-11-26 the 788 prompt
# ran 31,320 tokens at temperature 0 without an answer). Reproducibility comes from the per-call seed + the logged reply.
THINKING_SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5, "repetition_penalty": 1.0}


def reply_schema(key: str) -> Dict[str, Any]:
    """JSON schema for the ANSWER (content after the thinking): a 'reasoning' string and the required `key`. No length fields."""
    val: Dict[str, Any] = {"type": "array", "items": {"type": "object"}} if key == "plan" else {}
    props: Dict[str, Any] = {"reasoning": {"type": "string"}, key: val}
    if key == "plan":
        props["recall"] = {"type": "object"}             # optional read-only decision-memory lookup (core/decisions.py)
    return {"type": "object", "properties": props, "required": ["reasoning", key],
            "additionalProperties": True}


def repetition(text: str, n: int = 12, min_count: int = 3, flag_repeats: int = 10, flag_share: float = 0.10) -> Dict[str, Any]:
    """Diagnostic (never cuts a call): word 12-grams occurring min_count+ times in the reasoning. flag = one of them occurs
    flag_repeats+ times or repeated 12-grams cover more than flag_share of the reasoning (quoting a prompt line 3 times is not
    a loop; the 31k-token greedy loop repeated whole paragraphs)."""
    w = text.split()
    if len(w) < n * 2:
        return {"flag": False, "max_repeats": 0, "repeated_share": 0.0, "top": None}
    counts: Dict[tuple, int] = {}
    for k in range(len(w) - n + 1):
        g = tuple(w[k:k + n]); counts[g] = counts.get(g, 0) + 1
    rep = {g: c for g, c in counts.items() if c >= min_count}
    share = sum(c for c in rep.values()) / max(1, len(w) - n + 1)
    top = max(rep.items(), key=lambda x: x[1]) if rep else None
    return {"flag": bool(rep) and (top[1] >= flag_repeats or share > flag_share), "max_repeats": top[1] if top else 1,
            "repeated_share": round(share, 3), "top": " ".join(top[0])[:160] if top else None}


class QwenPlanner:
    """The ONE planner client for every robot team. Qwen3.5-35B with thinking ON and the model card's thinking-mode sampling,
    a fresh seed per call (logged), NO max_tokens, NO HTTP timeout (Dhruv 2026-11-26: no budget of any kind). The reply is
    streamed; reasoning stays in reasoning_content (server --reasoning-parser qwen3) and the answer is decoded under a JSON
    schema. Every call leaves `last_meta` (seed, finish_reason, usage incl. reasoning tokens, latency, repetition diagnostic,
    full reasoning_content and content). finish_reason 'length' can only mean the context is full: callers log CONTEXT_FULL.
    A server that rejects structured output gets the free-text path, reported by callers in the run's fallbacks list."""
    def __init__(self, url: str = QWEN_URL, model: str = QWEN_MODEL, structured: bool = os.environ.get("CROSSBOT_PLANNER_STRUCTURED", "1") != "0",
                 seed: Optional[int] = None, provider: str = PROVIDER):
        self.provider, self._or_key, self._dead = provider, None, None
        if provider == "openrouter":
            if (os.environ.get("CROSSBOT_OPENROUTER_MODEL") or OPENROUTER_MODEL) != OPENROUTER_MODEL:
                raise RuntimeError(f"openrouter planner is pinned to {OPENROUTER_MODEL}")
            if not structured:
                raise RuntimeError("openrouter planner requires structured output (CROSSBOT_PLANNER_STRUCTURED=0 refused)")
            self._or_key = os.environ.get("OPENROUTER_API_KEY") or None
            if not self._or_key:
                raise RuntimeError("CROSSBOT_PLANNER_PROVIDER=openrouter but OPENROUTER_API_KEY is not in this process environment")
            url, model = OPENROUTER_URL, OPENROUTER_MODEL
        elif provider != "local":
            raise RuntimeError(f"unknown CROSSBOT_PLANNER_PROVIDER {provider!r} (local|openrouter)")
        self.client = TPL.CosmosClient(url=url, model=model, timeout_s=None, max_tokens=None)
        self.model, self.structured = model, structured
        import random
        self._rng = random.Random(seed)
        self.calls, self.unstructured_fallbacks, self.context_full, self.repetition_flags = 0, 0, 0, 0
        self.last_meta: Dict[str, Any] = {}

    def request(self, prompt: str, key: Optional[str], seed: int):
        """(url, body, headers) for one call. Local: byte-identical to the previous request. OpenRouter: the same fields with
        OpenRouter's native reasoning switch instead of the vLLM chat-template kwarg, provider routing, usage always sent last."""
        c = self.client
        body: Dict[str, Any] = {"model": self.model, "messages": [{"role": "user", "content": prompt}], **THINKING_SAMPLING,
                                "seed": int(seed), "stream": True}
        if self.provider == "openrouter":
            body.update({"reasoning": {"enabled": True}, "provider": dict(OPENROUTER_ROUTING)})
            auth = self._or_key
        else:
            body.update({"stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": True}})
            auth = c.key
        if key is not None:
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "reply", "schema": reply_schema(key)}}
        return c.url + "/chat/completions", body, {"Authorization": "Bearer " + auth, "Content-Type": "application/json"}

    def _post(self, prompt: str, key: Optional[str], seed: int) -> Tuple[str, float]:
        import time, urllib.request
        if self._dead:
            raise RuntimeError(f"openrouter planner disabled after an earlier failure: {self._dead}")
        url, body, headers = self.request(prompt, key, seed)
        req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)
        t = time.time()
        rs, cs, finish, usage, t_first = [], [], None, {}, None
        served, gen_id, done = None, None, False
        try:
            with urllib.request.urlopen(req) as resp:                       # no timeout
                for raw in resp:
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue                                            # also OpenRouter ': OPENROUTER PROCESSING' keep-alives
                    data = line[5:].strip()
                    if data == "[DONE]":
                        done = True
                        break
                    ev = json.loads(data)
                    if ev.get("error") and self.provider == "openrouter":   # OpenRouter mid-stream error (HTTP status already 200)
                        er = ev["error"]
                        raise RuntimeError(f"stream error {er.get('code')}: {str(er.get('message'))[:200]}")
                    served, gen_id = ev.get("provider") or served, ev.get("id") or gen_id
                    if ev.get("usage"):
                        usage = ev["usage"]
                    for ch in ev.get("choices") or []:
                        d = ch.get("delta") or {}
                        r_ = d.get("reasoning_content") or d.get("reasoning")
                        if r_:
                            rs.append(r_); t_first = t_first or time.time()
                        if d.get("content"):
                            cs.append(d["content"]); t_first = t_first or time.time()
                        if ch.get("finish_reason"):
                            finish = ch["finish_reason"]
            if self.provider == "openrouter" and (not done or finish in (None, "error")):
                raise RuntimeError(f"incomplete stream (done={done}, finish_reason={finish})")
        except Exception as e:
            if self.provider == "openrouter":
                self._dead = f"{type(e).__name__}: {_http_detail(e)}"[:300]
                self.last_meta = {"seed": int(seed), "provider": "openrouter", "served_by": served, "generation_id": gen_id,
                                  "error": self._dead, "latency_s": round(time.time() - t, 1)}
            raise
        dt = time.time() - t
        reasoning, content = "".join(rs), "".join(cs)
        rep = repetition(reasoning)
        det = usage.get("completion_tokens_details") or {}
        self.last_meta = {"seed": int(seed), "finish_reason": finish, "prompt_tokens": usage.get("prompt_tokens"),
                          "completion_tokens": usage.get("completion_tokens"), "reasoning_tokens": det.get("reasoning_tokens"),
                          "latency_s": round(dt, 1), "first_token_s": round(t_first - t, 1) if t_first else None,
                          "structured": key is not None, "thinking": True, "sampling": THINKING_SAMPLING, "max_tokens": None,
                          "timeout_s": None, "reasoning_chars": len(reasoning), "content_chars": len(content), "repetition": rep,
                          "fallback": None, "reasoning_content": reasoning, "content": content,
                          "provider": self.provider, "served_by": served, "generation_id": gen_id, "cost": usage.get("cost"),
                          "length_cause": None if finish != "length" else ("provider output cap" if self.provider == "openrouter" else "context full")}
        if finish == "length":
            self.context_full += 1
        if rep["flag"]:
            self.repetition_flags += 1
        return "===== REASONING =====\n" + reasoning + "\n===== ANSWER =====\n" + content, dt

    def ask(self, prompt: str) -> Tuple[str, float]:
        self.calls += 1
        return self._post(prompt, None, self._rng.randrange(1, 2 ** 31 - 1))

    def ask_json(self, prompt: str, key: str = "plan", seed: Optional[int] = None) -> Tuple[Optional[Dict[str, Any]], str, float]:
        """Ask and return the answer's JSON object containing `key` (None if none parsed)."""
        self.calls += 1
        seed = self._rng.randrange(1, 2 ** 31 - 1) if seed is None else int(seed)
        fb = None
        if self.structured:
            try:
                txt, dt = self._post(prompt, key, seed)
            except Exception as e:
                if "HTTP Error 4" not in str(e) or self.provider == "openrouter":      # hosted trial: fail closed, no free text
                    raise
                self.unstructured_fallbacks += 1
                fb = {"id": "PLANNER-FREETEXT", "where": "QwenPlanner.ask_json", "why": f"server rejected structured output: {str(e)[:160]}"}
                txt, dt = self._post(prompt, None, seed)
        else:
            fb = {"id": "PLANNER-FREETEXT", "where": "QwenPlanner.ask_json", "why": "structured output disabled (CROSSBOT_PLANNER_STRUCTURED=0)"}
            txt, dt = self._post(prompt, None, seed)
        self.last_meta["fallback"] = fb
        content = self.last_meta.get("content") or ""
        try:
            o = json.loads(content)
            if isinstance(o, dict) and key in o:
                return o, txt, dt
        except Exception:
            pass
        return last_json(content, key), txt, dt


def _http_detail(e: Exception) -> str:
    """Error text for logs: HTTP status plus the provider's error message (never request headers)."""
    s = str(e)
    try:
        if hasattr(e, "read"):
            j = json.loads(e.read().decode("utf-8", "replace"))
            s += " " + str((j.get("error") or {}).get("message") or j)[:200]
    except Exception:
        pass
    return s


def last_json(txt: str, key: str) -> Optional[Dict[str, Any]]:
    if key == "plan":
        return TPL.parse_plan(txt)
    best = None
    for m in re.finditer(r"\{", txt):
        depth = 0
        for j in range(m.start(), len(txt)):
            depth += txt[j] == "{"; depth -= txt[j] == "}"
            if depth == 0:
                try:
                    o = json.loads(txt[m.start():j + 1])
                    if isinstance(o, dict) and key in o:
                        best = o
                except Exception:
                    pass
                break
    return best


class ScriptedPlanner:
    """Deterministic stand-in with the same interface (for framework smoke runs WITHOUT the model; never reported as the
    system). Returns canned replies in order."""
    def __init__(self, replies):
        self.replies, self.model, self.calls = list(replies), "scripted", 0

    def ask(self, prompt):
        self.calls += 1
        return (self.replies.pop(0) if self.replies else '{"plan": [], "goal_holds": true}'), 0.0

    def ask_json(self, prompt, key="plan"):
        txt, dt = self.ask(prompt)
        return last_json(txt, key), txt, dt
