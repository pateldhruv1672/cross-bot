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


class QwenPlanner:
    def __init__(self, url: str = QWEN_URL, model: str = QWEN_MODEL, max_tokens: int = 2500, timeout_s: float = 240.0):
        os.environ.setdefault("CROSSBOT_PLANNER_THINKING", "off")
        self.client = TPL.CosmosClient(url=url, model=model, timeout_s=timeout_s, max_tokens=max_tokens)
        self.model = model
        self.calls = 0

    def ask(self, prompt: str) -> Tuple[str, float]:
        self.calls += 1
        return self.client.ask(prompt)

    def ask_json(self, prompt: str, key: str = "plan") -> Tuple[Optional[Dict[str, Any]], str, float]:
        """Ask and return the last JSON object in the reply containing `key` (None if none parsed)."""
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
