"""Unit tests for crossbot.cosmos (no server needed). Live check: CROSSBOT_COSMOS_LIVE=1 pytest tests/test_cosmos_client.py"""
import json, os
import pytest
from crossbot import cosmos
from crossbot.cosmos import CosmosReasoner, split_reasoning


def test_split_reasoning_parser_fields():
    assert split_reasoning({"reasoning": " r ", "content": " a "}) == ("r", "a")
    assert split_reasoning({"reasoning_content": "r", "content": "a"}) == ("r", "a")


def test_split_reasoning_raw_tags():
    assert split_reasoning({"content": "<think>\nwhy\n</think>\n\n<answer>\nyes\n</answer>"}) == ("why", "yes")
    assert split_reasoning({"content": "why</think>\nno"}) == ("why", "no")
    assert split_reasoning({"content": "plain"}) == ("", "plain")
    assert split_reasoning({"content": None}) == ("", "")


def test_config_precedence_and_no_key_in_repr(monkeypatch, tmp_path):
    monkeypatch.setattr(cosmos, "ENV_FILES", (str(tmp_path / "cosmos.env"),))
    (tmp_path / "cosmos.env").write_text("CROSSBOT_COSMOS_BASE_URL=http://x:1/v1\nCROSSBOT_COSMOS_API_KEY=filekey\n")
    for k in ("CROSSBOT_COSMOS_BASE_URL", "CROSSBOT_COSMOS_API_KEY", "CROSSBOT_COSMOS_MODEL"):
        monkeypatch.delenv(k, raising=False)
    c = CosmosReasoner()
    assert c.base_url == "http://x:1/v1" and c.model == "cosmos-reason2-8b" and c._api_key == "filekey"
    assert "filekey" not in repr(c)
    monkeypatch.setenv("CROSSBOT_COSMOS_BASE_URL", "http://env:2/v1/")
    assert CosmosReasoner().base_url == "http://env:2/v1"
    assert CosmosReasoner(base_url="http://arg:3/v1").base_url == "http://arg:3/v1"


def test_default_is_not_qwen():
    import crossbot.vlm as vlm
    assert vlm.DEFAULT_MODEL != cosmos.DEFAULT_MODEL and ":8001" in cosmos.DEFAULT_BASE_URL


def test_request_shape(monkeypatch, tmp_path):
    img = tmp_path / "f.png"; img.write_bytes(b"\x89PNG fake")
    sent = {}

    class R:
        def raise_for_status(self): pass
        def json(self):
            return {"choices": [{"message": {"reasoning": "gripper is open", "content": "{\"ok\": true}"}, "finish_reason": "stop"}],
                    "usage": {"completion_tokens": 5}}

    def post(url, headers, json, timeout):
        sent.update(url=url, headers=headers, body=json); return R()

    import requests
    monkeypatch.setattr(requests, "post", post)
    c = CosmosReasoner(base_url="http://h:8001/v1", api_key="k", model="m")
    assert c.json("Is the gripper open?", [str(img)]) == {"ok": True}
    msgs = sent["body"]["messages"]
    assert sent["url"] == "http://h:8001/v1/chat/completions" and sent["headers"]["Authorization"] == "Bearer k"
    assert msgs[1]["content"][0]["image_url"]["url"].startswith("data:image/png;base64,")
    assert "<think>" in msgs[1]["content"][-1]["text"] and sent["body"]["max_tokens"] == 4096
    r = c.ask("q", video_url="http://v/clip.mp4")
    assert sent["body"]["mm_processor_kwargs"] == {"fps": 4} and r.reasoning == "gripper is open"


@pytest.mark.skipif(os.environ.get("CROSSBOT_COSMOS_LIVE") != "1", reason="live endpoint test is opt-in")
def test_live_endpoint():
    c = CosmosReasoner(timeout=300)
    assert c.health()
    r = c.ask("A cup is at the edge of a table and a robot arm sweeps toward it. What happens next? One sentence.", max_tokens=1024)
    assert r.answer and r.finish_reason in ("stop", "length")
