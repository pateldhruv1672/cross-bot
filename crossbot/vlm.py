"""VLM access. Production: any OpenAI-compatible chat endpoint (env CROSSBOT_VLM_BASE_URL, CROSSBOT_VLM_API_KEY,
CROSSBOT_VLM_MODEL). Tests: ScriptedVLM returns canned JSON by prompt kind, so logic can be tested without a model.
The papers used gemini-3-flash-preview (MessyNav) and an unnamed VLM (MessyMem); model choice is a variable here."""
from __future__ import annotations
import base64, json, os, re
from typing import Any, Callable, Dict, List, Optional


def parse_json(text: str) -> Dict[str, Any]:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("VLM reply has no JSON object: " + text[:200])
    return json.loads(m.group(0))


# Default endpoint: the vLLM server on the DGX Spark (Qwen3.5-35B-A3B-FP8), reachable over Tailscale.
# Key files (never in git): Spark ~/.config/crossbot/vllm.env (VLLM_API_KEY=...), laptop ~/.crossbot/vllm.env
# (CROSSBOT_VLM_BASE_URL / CROSSBOT_VLM_MODEL / CROSSBOT_VLM_API_KEY). Environment variables override both.
DEFAULT_BASE_URL = "http://100.104.2.79:8000/v1"
DEFAULT_MODEL = "qwen3.5-35b-a3b"
KEY_FILES = ("~/.config/crossbot/vllm.env", "~/.crossbot/vllm.env")


def _env_files() -> Dict[str, str]:
    out: Dict[str, str] = {}
    for f in KEY_FILES:
        p = os.path.expanduser(f)
        if os.path.exists(p):
            for line in open(p):
                if "=" in line:
                    k, v = line.strip().split("=", 1); out.setdefault(k, v)
    return out


class OpenAICompatibleVLM:
    def __init__(self, base_url: Optional[str] = None, api_key: Optional[str] = None, model: Optional[str] = None, timeout: float = 120,
                 thinking: bool = False, max_tokens: int = 1024):
        f = _env_files()
        self.base_url = (base_url or os.environ.get("CROSSBOT_VLM_BASE_URL") or f.get("CROSSBOT_VLM_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
        self.api_key = api_key or os.environ.get("CROSSBOT_VLM_API_KEY") or f.get("CROSSBOT_VLM_API_KEY") or f.get("VLLM_API_KEY", "")
        self.model = model or os.environ.get("CROSSBOT_VLM_MODEL") or f.get("CROSSBOT_VLM_MODEL") or DEFAULT_MODEL
        self.timeout, self.thinking, self.max_tokens = timeout, thinking, max_tokens

    def json(self, prompt: str, images: Optional[List[str]] = None, kind: str = "") -> Dict[str, Any]:
        import requests
        content: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
        for p in images or []:
            b64 = base64.b64encode(open(p, "rb").read()).decode()
            content.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}})
        r = requests.post(self.base_url + "/chat/completions", timeout=self.timeout,
                          headers={"Authorization": "Bearer " + self.api_key} if self.api_key else {},
                          json={"model": self.model, "messages": [{"role": "user", "content": content}], "max_tokens": self.max_tokens,
                                "response_format": {"type": "json_object"}, "chat_template_kwargs": {"enable_thinking": self.thinking}})
        r.raise_for_status()
        return parse_json(r.json()["choices"][0]["message"]["content"])


class ScriptedVLM:
    """handlers: kind -> fn(prompt, images) -> dict. Records every call for assertions."""
    def __init__(self, handlers: Dict[str, Callable[[str, List[str]], Dict[str, Any]]]):
        self.handlers = handlers
        self.calls: List[Dict[str, Any]] = []

    def json(self, prompt: str, images: Optional[List[str]] = None, kind: str = "") -> Dict[str, Any]:
        self.calls.append({"kind": kind, "prompt": prompt, "images": list(images or [])})
        if kind not in self.handlers:
            raise KeyError(f"ScriptedVLM has no handler for {kind!r}")
        return self.handlers[kind](prompt, list(images or []))
