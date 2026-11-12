"""Held-out query wording: an independent LLM rephrases each benchmark question (same meaning, same answer, same
clock time, possibly a different natural description of the object). Run once and FREEZE the output to a JSON file,
so retrievers developed later are always scored against wording their author never saw.

    python -m crossbot.bench.paraphrase --config configs/bench/heldout.yaml --out data/bench/paraphrases_heldout.json
Needs an OpenAI-compatible endpoint: CROSSBOT_LLM_BASE_URL, CROSSBOT_LLM_API_KEY, CROSSBOT_LLM_MODEL.
"""
from __future__ import annotations
import argparse, json, os
from typing import Dict, List

PROMPT = """You rewrite questions that people in a robotics lab might ask a robot about where things and people are, door states, cabinet contents, and what robots did.
Rewrite each question the way a different person would naturally say it. Rules:
- Keep exactly the same meaning and the same answer.
- Keep any clock time exactly as written (e.g. 10:42).
- Keep which object, person, door, cabinet or robot is meant. You may describe it differently (e.g. "the shears" -> "the pair of scissors"), but never make it ambiguous with other objects of the same kind and colour.
- Do not add or remove constraints. Vary sentence structure; do not just swap one word.
Return JSON: {"items": [{"qid": "...", "text": "..."}]}
Questions:
"""


def paraphrase(queries: List[dict], post, batch: int = 25) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for i in range(0, len(queries), batch):
        chunk = queries[i:i + batch]
        body = PROMPT + "\n".join(json.dumps({"qid": q["qid"], "text": q["text"]}) for q in chunk)
        res = post(body)
        for it in res.get("items", []):
            if it.get("qid") in {q["qid"] for q in chunk} and it.get("text"):
                out[it["qid"]] = it["text"].strip()
    return out


def openai_post(base_url: str, model: str, headers: dict):
    import requests

    def post(prompt: str) -> dict:
        r = requests.post(base_url.rstrip("/") + "/chat/completions", headers=headers, timeout=300, allow_redirects=False,
                          json={"model": model, "messages": [{"role": "user", "content": prompt}], "response_format": {"type": "json_object"}})
        r.raise_for_status()
        return json.loads(r.json()["choices"][0]["message"]["content"])
    return post


def main():
    import yaml
    from .labworld import LabWorld
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); cfg = yaml.safe_load(open(a.config))
    post = openai_post(os.environ["CROSSBOT_LLM_BASE_URL"], os.environ["CROSSBOT_LLM_MODEL"],
                       {"Authorization": "Bearer " + os.environ.get("CROSSBOT_LLM_API_KEY", "")})
    res = {}
    for w in cfg["worlds"]:
        world = LabWorld(seed=w["seed"], minutes=w["minutes"], distractors=w["distractors"], people=w.get("people", 8), p_obs=w.get("p_obs", 0.9))
        world.run(); qs = world.queries(per_type=cfg.get("queries_per_type", 20), seed=w["seed"])
        key = f"s{w['seed']}_m{w['minutes']}_d{w['distractors']}"
        res[key] = paraphrase([{"qid": q.qid, "text": q.text} for q in qs], post)
    json.dump({"model": os.environ["CROSSBOT_LLM_MODEL"], "prompt": PROMPT, "worlds": res}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
