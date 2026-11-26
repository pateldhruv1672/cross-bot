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


REASONING_MAX_CHARS = int(os.environ.get("CROSSBOT_PLANNER_REASONING_CHARS", "900"))


def reply_schema(key: str) -> Dict[str, Any]:
    """JSON schema for a planner reply: a SHORT 'reasoning' string first, then the required `key`. Other fields stay free
    (additionalProperties), so each caller's own reply format is unchanged; only the length of free text is bounded."""
    val: Dict[str, Any] = {"type": "array", "items": {"type": "object"}} if key == "plan" else {}
    return {"type": "object", "properties": {"reasoning": {"type": "string", "maxLength": REASONING_MAX_CHARS}, key: val},
            "required": ["reasoning", key], "additionalProperties": True}


class QwenPlanner:
    """Replies are decoded under a JSON schema (vLLM structured outputs): the model cannot spend its token budget on free
    reasoning before the JSON (xArm 788 trial 2026-11-26: 11 consecutive replies were reasoning cut off at max_tokens with no
    JSON). If the server rejects structured output, the call falls back to free text and the fallback is counted."""
    def __init__(self, url: str = QWEN_URL, model: str = QWEN_MODEL, max_tokens: int = 2500, timeout_s: float = 240.0,
                 structured: bool = os.environ.get("CROSSBOT_PLANNER_STRUCTURED", "1") != "0"):
        os.environ.setdefault("CROSSBOT_PLANNER_THINKING", "off")
        self.client = TPL.CosmosClient(url=url, model=model, timeout_s=timeout_s, max_tokens=max_tokens)
        self.model, self.structured = model, structured
        self.calls, self.unstructured_fallbacks, self.truncated = 0, 0, 0

    def ask(self, prompt: str) -> Tuple[str, float]:
        self.calls += 1
        return self.client.ask(prompt)

    def _ask_structured(self, prompt: str, key: str) -> Tuple[str, float]:
        import time, urllib.request
        c = self.client
        body = {"model": self.model, "temperature": 0, "max_tokens": c.max_tokens, "messages": [{"role": "user", "content": prompt}],
                "chat_template_kwargs": {"enable_thinking": False},
                "response_format": {"type": "json_schema", "json_schema": {"name": "reply", "schema": reply_schema(key)}}}
        req = urllib.request.Request(c.url + "/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Authorization": "Bearer " + c.key, "Content-Type": "application/json"})
        t = time.time()
        ch = json.load(urllib.request.urlopen(req, timeout=c.timeout_s))["choices"][0]
        if ch.get("finish_reason") == "length":
            self.truncated += 1
        m = ch["message"]
        self._last_content = str(m.get("content") or "")
        return "\n".join(str(m.get(k) or "") for k in ("reasoning_content", "reasoning", "content")), time.time() - t

    def ask_json(self, prompt: str, key: str = "plan") -> Tuple[Optional[Dict[str, Any]], str, float]:
        """Ask and return the last JSON object in the reply containing `key` (None if none parsed)."""
        if self.structured:
            self.calls += 1
            try:
                txt, dt = self._ask_structured(prompt, key)
                try:                                     # structured content is exactly one JSON object
                    o = json.loads(self._last_content)
                    if isinstance(o, dict) and key in o:
                        return o, txt, dt
                except Exception:
                    pass
                return last_json(txt, key), txt, dt
            except Exception as e:                       # e.g. a server without structured outputs: labelled, counted
                if "HTTP Error 4" not in str(e):
                    raise
                self.unstructured_fallbacks += 1
                self.calls -= 1
        txt, dt = self.ask(prompt)
        return last_json(txt, key), txt, dt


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
