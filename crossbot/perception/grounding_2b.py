"""Object grounding through the fine-tuned Cosmos-Reason2-2B RoboPoint LoRA (served by crossbot-cosmos2b-lora, model "robopoint").

Used only when CROSSBOT_GROUNDING=cosmos2b-lora (run_cafe.ps1 -Grounding cosmos2b-lora). Scene reasoning (people, Go2 survey views)
stays on Cosmos-Reason2-8B. The answer is one more vote next to SAM 3 candidates, never the only placement signal: callers keep their
SAM 3 agreement checks, and an unreachable server returns None so the caller records its own fallback.

Prompt and parsing follow the RoboPoint protocol the adapter was trained and evaluated with (tools/cosmos_pointing/eval_pointing.py on
vlm/cosmos-pointing): question + list-of-tuples suffix, greedy decoding, normalised coordinates in 0-1 (or 0-1000, also accepted).
"""
import base64, io, json, os, re, time, urllib.request

import numpy as np

GROUNDING_URL = os.environ.get("CROSSBOT_GROUNDING_URL", "http://127.0.0.1:8012").rstrip("/")
GROUNDING_MODEL = os.environ.get("CROSSBOT_GROUNDING_MODEL", "robopoint")
SUFFIX = (" Your answer should be formatted as a list of tuples, i.e. [(x1, y1), (x2, y2), ...], where each tuple contains "
          "the x and y coordinates of a point satisfying the conditions above. The coordinates should be between 0 and 1, "
          "indicating the normalized pixel locations of the points in the image.")


def enabled() -> bool:
    return os.environ.get("CROSSBOT_GROUNDING", "cosmos8b") == "cosmos2b-lora"


def parse_points(text: str):
    nums = re.findall(r"\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)", text)
    pts = [(float(a), float(b)) for a, b in nums]
    if not pts:
        pts = [(float(a), float(b)) for a, b in re.findall(r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]", text)]
    if not pts:
        return []
    if all(0 <= x <= 1 and 0 <= y <= 1 for x, y in pts):
        return pts
    return [(x / 1000.0, y / 1000.0) for x, y in pts]


def point(rgb: np.ndarray, query: str, timeout_s: float = 20.0):
    """((x_px, y_px) or None, raw text). The point is the median of the returned points (RoboPoint answers several points on the
    object); raw text is prefixed with [2b-lora] and the latency so journals show which grounding answered."""
    from PIL import Image
    h, w = rgb.shape[:2]
    buf = io.BytesIO(); Image.fromarray(np.asarray(rgb, np.uint8)).save(buf, "PNG")
    q = query.strip()
    body = {"model": GROUNDING_MODEL, "temperature": 0.0, "top_p": 1.0, "max_tokens": 128, "seed": 0,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()}},
                {"type": "text", "text": q + SUFFIX}]}]}
    req = urllib.request.Request(GROUNDING_URL + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        txt = json.load(urllib.request.urlopen(req, timeout=timeout_s))["choices"][0]["message"].get("content") or ""
    except Exception as ex:
        return None, "[2b-lora] error: " + str(ex)[:120]
    tag = "[2b-lora %.2fs] " % (time.time() - t0)
    pts = parse_points(txt)
    if not pts:
        return None, tag + txt[-200:]
    xs = sorted(p[0] for p in pts); ys = sorted(p[1] for p in pts)
    return (xs[len(xs) // 2] * w, ys[len(ys) // 2] * h), tag + txt[-200:]
