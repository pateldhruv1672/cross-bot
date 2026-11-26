"""Qwen planner client: the ONE reasoning model per robot (Qwen3.5-35B-A3B-FP8 on the Spark, vLLM docker crossbot-qwen35,
OpenAI-compatible at 127.0.0.1:8002; laptop reaches it over Tailscale 100.104.2.79:8002). Thinking OFF for planning (with
thinking on it ran out of 6000 tokens without emitting JSON). Reuses crossbot.runtime.task_planner (client, JSON parsing,
skill/rule/reach/fact rendering) so the goal-planning prompt stays one implementation."""
from __future__ import annotations
import json, os, re
from typing import Any, Dict, Optional, Tuple

from ....runtime import task_planner as TPL

QWEN_URL = os.environ.get("CROSSBOT_QWEN_URL", "http://127.0.0.1:8002/v1")
QWEN_MODEL = os.environ.get("CROSSBOT_QWEN_MODEL", "qwen3.5-35b-a3b")


def reply_schema(key: str) -> Dict[str, Any]:
    """JSON schema for the planner's ANSWER (the content after Qwen's thinking): a 'reasoning' string and the required `key`.
    No length bounds (Dhruv 2026-11-26 00:39: no budget of any kind for this experiment). Other fields stay free."""
    val: Dict[str, Any] = {"type": "array", "items": {"type": "object"}} if key == "plan" else {}
    return {"type": "object", "properties": {"reasoning": {"type": "string"}, key: val}, "required": ["reasoning", key],
            "additionalProperties": True}


class QwenPlanner:
    """Qwen3.5-35B planner, thinking ON, NO max_tokens (vLLM allows up to the context), NO HTTP timeout, answer decoded under a
    JSON schema after the reasoning (vLLM structured outputs with the qwen3 reasoning parser). Every call leaves `last_meta`:
    finish_reason, prompt/completion tokens, latency, whether structured output was used, and the full reasoning_content.
    finish_reason == 'length' means the CONTEXT is full (there is no other limit): callers log CONTEXT_FULL. If the server
    rejects structured output the call falls back to free text and `last_meta['fallback']` says so; callers report it in the
    run's fallbacks list. Env CROSSBOT_PLANNER_BUDGET=1 restores the earlier bounded settings (max_tokens 2500, 240 s, thinking off)."""
    def __init__(self, url: str = QWEN_URL, model: str = QWEN_MODEL, max_tokens: Optional[int] = None, timeout_s: Optional[float] = None,
                 structured: bool = os.environ.get("CROSSBOT_PLANNER_STRUCTURED", "1") != "0",
                 thinking: bool = os.environ.get("CROSSBOT_PLANNER_THINKING_ON", "1") != "0"):
        if os.environ.get("CROSSBOT_PLANNER_BUDGET") == "1":
            max_tokens, timeout_s, thinking = max_tokens or 2500, timeout_s or 240.0, False
        self.client = TPL.CosmosClient(url=url, model=model, timeout_s=timeout_s, max_tokens=max_tokens)
        self.model, self.structured, self.thinking = model, structured, thinking
        self.max_tokens, self.timeout_s = max_tokens, timeout_s
        self.calls, self.unstructured_fallbacks, self.context_full = 0, 0, 0
        self.last_meta: Dict[str, Any] = {}

    def _post(self, prompt: str, key: Optional[str]) -> Tuple[str, float]:
        import time, urllib.request
        c = self.client
        body: Dict[str, Any] = {"model": self.model, "temperature": 0, "messages": [{"role": "user", "content": prompt}],
                                "chat_template_kwargs": {"enable_thinking": bool(self.thinking)}}
        if self.max_tokens:
            body["max_tokens"] = int(self.max_tokens)
        if key is not None:
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "reply", "schema": reply_schema(key)}}
        req = urllib.request.Request(c.url + "/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Authorization": "Bearer " + c.key, "Content-Type": "application/json"})
        t = time.time()
        resp = urllib.request.urlopen(req, timeout=self.timeout_s) if self.timeout_s else urllib.request.urlopen(req)
        d = json.load(resp)
        dt = time.time() - t
        ch, u = d["choices"][0], d.get("usage") or {}
        m = ch["message"]
        reasoning = str(m.get("reasoning_content") or m.get("reasoning") or "")
        content = str(m.get("content") or "")
        self.last_meta = {"finish_reason": ch.get("finish_reason"), "prompt_tokens": u.get("prompt_tokens"),
                          "completion_tokens": u.get("completion_tokens"), "latency_s": round(dt, 1), "structured": key is not None,
                          "thinking": bool(self.thinking), "max_tokens": self.max_tokens, "timeout_s": self.timeout_s,
                          "reasoning_chars": len(reasoning), "content_chars": len(content), "fallback": None,
                          "reasoning_content": reasoning, "content": content}
        if ch.get("finish_reason") == "length":
            self.context_full += 1
        # full record: reasoning first, then the answer (planner_calls files keep both)
        return "===== REASONING =====\n" + reasoning + "\n===== ANSWER =====\n" + content, dt

    def ask(self, prompt: str) -> Tuple[str, float]:
        self.calls += 1
        return self._post(prompt, None)

    def ask_json(self, prompt: str, key: str = "plan") -> Tuple[Optional[Dict[str, Any]], str, float]:
        """Ask and return the answer's JSON object containing `key` (None if none parsed)."""
        self.calls += 1
        fb = None
        if self.structured:
            try:
                txt, dt = self._post(prompt, key)
            except Exception as e:
                if "HTTP Error 4" not in str(e):
                    raise
                self.unstructured_fallbacks += 1
                fb = {"id": "PLANNER-FREETEXT", "where": "QwenPlanner.ask_json", "why": f"server rejected structured output: {str(e)[:160]}"}
                txt, dt = self._post(prompt, None)
        else:
            fb = {"id": "PLANNER-FREETEXT", "where": "QwenPlanner.ask_json", "why": "structured output disabled (CROSSBOT_PLANNER_STRUCTURED=0)"}
            txt, dt = self._post(prompt, None)
        self.last_meta["fallback"] = fb
        content = self.last_meta.get("content") or ""
        try:
            o = json.loads(content)
            if isinstance(o, dict) and key in o:
                return o, txt, dt
        except Exception:
            pass
        return last_json(content, key) or last_json(txt, key), txt, dt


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
