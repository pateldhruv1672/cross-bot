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
                 thinking: bool = False, max_tokens: int = 1024, temperature: Optional[float] = None, top_p: Optional[float] = None,
                 top_k: Optional[int] = None, seed: Optional[int] = None, max_tokens_by_kind: Optional[Dict[str, int]] = None):
        """Sampling controls are sent only when set (None = server default, main's behaviour). max_tokens_by_kind overrides
        max_tokens per prompt kind (e.g. a short completion check). After each call ``last`` holds usage, finish_reason,
        raw text and latency for logging (docs/strategies/plan.md)."""
        f = _env_files()
        self.base_url = (base_url or os.environ.get("CROSSBOT_VLM_BASE_URL") or f.get("CROSSBOT_VLM_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
        self.api_key = api_key or os.environ.get("CROSSBOT_VLM_API_KEY") or f.get("CROSSBOT_VLM_API_KEY") or f.get("VLLM_API_KEY", "")
        self.model = model or os.environ.get("CROSSBOT_VLM_MODEL") or f.get("CROSSBOT_VLM_MODEL") or DEFAULT_MODEL
        self.timeout, self.thinking, self.max_tokens = timeout, thinking, max_tokens
        self.temperature, self.top_p, self.top_k, self.seed = temperature, top_p, top_k, seed
        self.max_tokens_by_kind = dict(max_tokens_by_kind or {})
        self.last: Dict[str, Any] = {}

    def payload(self, content: List[Dict[str, Any]], kind: str = "") -> Dict[str, Any]:
        body = {"model": self.model, "messages": [{"role": "user", "content": content}], "max_tokens": self.max_tokens_by_kind.get(kind, self.max_tokens),
                "response_format": {"type": "json_object"}, "chat_template_kwargs": {"enable_thinking": self.thinking}}
        for k in ("temperature", "top_p", "top_k", "seed"):
            if getattr(self, k) is not None:
                body[k] = getattr(self, k)
        return body

    def json(self, prompt: str, images: Optional[List[str]] = None, kind: str = "") -> Dict[str, Any]:
        import requests
        content: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
        for p in images or []:
            b64 = base64.b64encode(open(p, "rb").read()).decode()
            content.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}})
        import time as _time
        body = self.payload(content, kind)
        t0 = _time.time()
        self.last = {"kind": kind, "request": {k: v for k, v in body.items() if k != "messages"}}
        r = requests.post(self.base_url + "/chat/completions", timeout=self.timeout,
                          headers={"Authorization": "Bearer " + self.api_key} if self.api_key else {}, json=body)
        r.raise_for_status()
        j = r.json()
        msg = j["choices"][0]["message"]
        # reasoning models served by vLLM with a reasoning parser (Cosmos-Reason2) can return the whole answer in
        # reasoning_content with content None
        text = msg.get("content") or msg.get("reasoning_content") or msg.get("reasoning") or ""
        self.last.update(latency_s=round(_time.time() - t0, 3), usage=j.get("usage"), finish_reason=j["choices"][0].get("finish_reason"), text=text)
        return parse_json(text)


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
