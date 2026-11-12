"""Optional second-opinion physical reasoner: NVIDIA Cosmos-Reason2-8B served by vLLM on the DGX Spark
(container crossbot-cosmos, port 8001; see docs/COSMOS_SERVING.md). Qwen3.5 in crossbot/vlm.py stays the default VLM;
nothing here is picked up implicitly, callers construct CosmosReasoner explicitly.

Config precedence: constructor args > env (CROSSBOT_COSMOS_BASE_URL / _MODEL / _API_KEY) > ~/.crossbot/cosmos.env
(laptop) > VLLM_API_KEY in ~/.config/crossbot/vllm.env (Spark; same key as Qwen) > defaults.
Model card guidance: ask for <think>..</think> then the answer; max_tokens >= 4096 for long reasoning; video at fps 4.
"""
from __future__ import annotations
import base64, json, mimetypes, os, re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

DEFAULT_BASE_URL = "http://100.104.2.79:8001/v1"
DEFAULT_MODEL = "cosmos-reason2-8b"
ENV_FILES = ("~/.crossbot/cosmos.env", "~/.config/crossbot/vllm.env")
REASONING_SUFFIX = ("Answer the question using the following format:\n\n<think>\nYour reasoning.\n</think>\n\n"
                    "Write your final answer immediately after the </think> tag.")


def _env_files() -> Dict[str, str]:
    out: Dict[str, str] = {}
    for f in ENV_FILES:
        p = os.path.expanduser(f)
        if os.path.exists(p):
            for line in open(p, encoding="utf-8"):
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    out.setdefault(k.strip(), v.strip())
    return out


def split_reasoning(message: Dict[str, Any]) -> "tuple[str, str]":
    """Return (reasoning, answer) from an OpenAI chat message. Handles the vLLM qwen3 reasoning parser fields
    (reasoning / reasoning_content) and raw <think>/<answer> tags left in content."""
    reasoning = message.get("reasoning") or message.get("reasoning_content") or ""
    content = message.get("content") or ""
    m = re.search(r"<think>(.*?)</think>", content, re.S)
    if m:
        reasoning = reasoning or m.group(1)
        content = content[m.end():]
    elif "</think>" in content:  # opening tag consumed by the template
        head, content = content.split("</think>", 1)
        reasoning = reasoning or head
    a = re.search(r"<answer>(.*?)(?:</answer>|$)", content, re.S)
    if a:
        content = a.group(1)
    return reasoning.strip(), content.strip()


def _data_url(path: str) -> str:
    mime = mimetypes.guess_type(path)[0] or "image/png"
    return f"data:{mime};base64," + base64.b64encode(open(path, "rb").read()).decode()


@dataclass
class CosmosReply:
    answer: str
    reasoning: str
    finish_reason: str
    usage: Dict[str, Any] = field(default_factory=dict)


class CosmosReasoner:
    def __init__(self, base_url: Optional[str] = None, api_key: Optional[str] = None, model: Optional[str] = None,
                 timeout: float = 300, max_tokens: int = 4096, temperature: float = 0.6):
        f = _env_files()
        self.base_url = (base_url or os.environ.get("CROSSBOT_COSMOS_BASE_URL") or f.get("CROSSBOT_COSMOS_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
        self._api_key = api_key or os.environ.get("CROSSBOT_COSMOS_API_KEY") or f.get("CROSSBOT_COSMOS_API_KEY") or f.get("VLLM_API_KEY", "")
        self.model = model or os.environ.get("CROSSBOT_COSMOS_MODEL") or f.get("CROSSBOT_COSMOS_MODEL") or DEFAULT_MODEL
        self.timeout, self.max_tokens, self.temperature = timeout, max_tokens, temperature

    def __repr__(self) -> str:  # never show the key
        return f"CosmosReasoner(base_url={self.base_url!r}, model={self.model!r}, key={'set' if self._api_key else 'unset'})"

    def _headers(self) -> Dict[str, str]:
        return {"Authorization": "Bearer " + self._api_key} if self._api_key else {}

    def build_messages(self, prompt: str, images: Optional[List[str]] = None, video_url: Optional[str] = None,
                       reasoning: bool = True) -> List[Dict[str, Any]]:
        content: List[Dict[str, Any]] = []
        for p in images or []:
            content.append({"type": "image_url", "image_url": {"url": p if p.startswith(("http", "data:")) else _data_url(p)}})
        if video_url:
            content.append({"type": "video_url", "video_url": {"url": video_url}})
        content.append({"type": "text", "text": prompt + ("\n" + REASONING_SUFFIX if reasoning else "")})
        return [{"role": "system", "content": [{"type": "text", "text": "You are a helpful assistant."}]},
                {"role": "user", "content": content}]

    def ask(self, prompt: str, images: Optional[List[str]] = None, video_url: Optional[str] = None,
            reasoning: bool = True, max_tokens: Optional[int] = None, fps: float = 4) -> CosmosReply:
        import requests
        body: Dict[str, Any] = {"model": self.model, "messages": self.build_messages(prompt, images, video_url, reasoning),
                                "max_tokens": max_tokens or self.max_tokens, "temperature": self.temperature}
        if video_url:
            body["mm_processor_kwargs"] = {"fps": fps}
        r = requests.post(self.base_url + "/chat/completions", headers=self._headers(), json=body, timeout=self.timeout)
        r.raise_for_status()
        ch = r.json()["choices"][0]
        reasoning_text, answer = split_reasoning(ch["message"])
        return CosmosReply(answer=answer, reasoning=reasoning_text, finish_reason=ch.get("finish_reason") or "",
                           usage=r.json().get("usage") or {})

    def json(self, prompt: str, images: Optional[List[str]] = None, kind: str = "") -> Dict[str, Any]:
        """Same interface as crossbot.vlm.OpenAICompatibleVLM.json, for explicit opt-in use by agents."""
        reply = self.ask(prompt + "\nThe final answer must be a single JSON object.", images)
        m = re.search(r"\{.*\}", reply.answer, re.S)
        if not m:
            raise ValueError("Cosmos reply has no JSON object: " + reply.answer[:200])
        return json.loads(m.group(0))

    def health(self) -> bool:
        import requests
        return requests.get(self.base_url.rsplit("/v1", 1)[0] + "/health", timeout=10).status_code == 200
