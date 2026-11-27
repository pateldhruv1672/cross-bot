"""
Batched pointing evaluation through a vLLM OpenAI-compatible server (Cosmos-Reason2-2B base or base + RoboPoint LoRA).

Reproduces eval_pointing.py (commit 3911c28) request for request, but keeps many requests in flight instead of one:
  - same item sets and order (load_sets), same question text and RoboPoint suffix rule (SUFFIX appended unless the
    question already mentions tuples), one image then the text in a single user turn, the model's own chat template
    with the generation prompt;
  - greedy decoding (temperature 0), max 256 new tokens, repetition penalty 1.0, special tokens skipped on decode;
    the model's generation_config sampling defaults (temperature 0.7, top_p 0.8, top_k 20) are overridden per request,
    as do_sample=False does in the sequential evaluator;
  - images are sent as the original file bytes (base64 data URL), not re-encoded; no processor overrides, so the
    server uses the same default image preprocessing as the HF processor;
  - parsing, scoring and overlays are imported from eval_pointing.py, so <set>_rows.json and report.json have the
    same structure and the same scorer. Server-side metadata (finish reason, token counts, latency) goes to a
    separate <set>_vllm_meta.json so the row files stay identical in schema.

vLLM and HF use different kernels, so bf16 numerics can differ and a few greedy outputs may diverge; compare the
rows with compare_rows.py against the sequential results before treating the two paths as interchangeable.

Requests that fail after the retries stop the run without writing a report: no failed item is scored as a miss.
Standard library only (asyncio + a thread pool), so it runs in the existing evaluation environment.

Example:
  python eval_pointing_vllm.py --base-url http://127.0.0.1:8012/v1 --served-model robopoint \
      --lora-label runs/lora_r32_robopoint25k/final --where2place where2place --out runs/w2p_vllm_lora --concurrency 64
"""
import argparse, asyncio, base64, concurrent.futures, json, mimetypes, sys, time, urllib.error, urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_pointing import SUFFIX, load_sets, overlay, parse, score  # noqa: E402  (shared protocol and scorer)

MAX_NEW_TOKENS = 256


def data_url(path):
    mime = mimetypes.guess_type(path)[0] or "image/png"
    return "data:%s;base64,%s" % (mime, base64.b64encode(Path(path).read_bytes()).decode("ascii"))


def build_request(served_model, item):
    q = item["question"].strip()
    if "tuples" not in q: q = q + SUFFIX
    return {
        "model": served_model,
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": data_url(item["image"])}},
            {"type": "text", "text": q}]}],
        "max_tokens": MAX_NEW_TOKENS,
        "temperature": 0.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0, "repetition_penalty": 1.0,
        "presence_penalty": 0.0, "frequency_penalty": 0.0,
        "n": 1, "seed": 0, "skip_special_tokens": True,
    }


def post(url, body, timeout, retries):
    data = json.dumps(body).encode("utf-8"); last = None
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                out = json.loads(r.read().decode("utf-8"))
            return out, time.time() - t0, attempt
        except urllib.error.HTTPError as e:  # 4xx is a request problem: do not retry
            msg = e.read().decode("utf-8", "replace")[:500]
            if e.code < 500: raise RuntimeError("HTTP %d: %s" % (e.code, msg))
            last = "HTTP %d: %s" % (e.code, msg)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            last = repr(e)
        time.sleep(2 * (attempt + 1))
    raise RuntimeError("request failed after %d attempts: %s" % (retries + 1, last))


async def run_set(name, items, a, pool):
    loop = asyncio.get_running_loop(); url = a.base_url.rstrip("/") + "/chat/completions"
    sem = asyncio.Semaphore(a.concurrency); done = [0]; t0 = time.time()

    async def one(i, it):
        async with sem:
            out, dt, retries = await loop.run_in_executor(pool, post, url, build_request(a.served_model, it), a.timeout, a.retries)
        ch = out["choices"][0]; txt = ch["message"].get("content") or ""
        done[0] += 1
        if done[0] % 100 == 0 or done[0] == len(items):
            print("%s %d/%d %.1fs" % (name, done[0], len(items), time.time() - t0), flush=True)
        return i, txt, {"i": i, "finish_reason": ch.get("finish_reason"), "usage": out.get("usage"),
                        "latency_s": round(dt, 3), "retries": retries}

    results = await asyncio.gather(*(one(i, it) for i, it in enumerate(items)))
    wall = time.time() - t0
    results.sort(key=lambda r: r[0])
    return results, wall


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True, help="OpenAI-compatible root, e.g. http://127.0.0.1:8012/v1")
    ap.add_argument("--served-model", required=True, help="served base name, or the --lora-modules name for the adapter")
    ap.add_argument("--model-label", default="models/Cosmos-Reason2-2B", help="written to report.json 'model' as in eval_pointing")
    ap.add_argument("--lora-label", default=None, help="adapter path written to report.json 'lora' (null for base)")
    ap.add_argument("--where2place", default=None); ap.add_argument("--behavior", default=None); ap.add_argument("--coffee", default=None)
    ap.add_argument("--out", required=True); ap.add_argument("--overlays", type=int, default=24); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=64); ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--retries", type=int, default=2)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    report = {"model": a.model_label, "lora": a.lora_label, "sets": {},
              "backend": {"kind": "vllm-openai", "base_url": a.base_url, "served_model": a.served_model,
                          "concurrency": a.concurrency, "max_new_tokens": MAX_NEW_TOKENS, "decoding": "greedy",
                          "protocol": "eval_pointing.py @3911c28"}}
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=a.concurrency)
    for name, items in load_sets(a).items():
        if a.limit: items = items[: a.limit]
        results, wall = asyncio.run(run_set(name, items, a, pool))
        rows = []; meta = []
        for (i, txt, m), it in zip(results, items):
            pts, mode = parse(txt)
            mask = np.array(Image.open(it["mask"]).convert("L")) > 127
            s = score(pts, mask)
            rows.append({"i": i, "kind": it.get("kind"), "question": it["question"], "image": it["image"], "raw": txt[-400:],
                         "points": pts, "coord_mode": mode, "score": s})
            meta.append(m)
            if i < a.overlays: overlay(it["image"], mask, pts, out / "overlays" / f"{name}_{i:03d}.png")
        by_kind = {}
        for r in rows: by_kind.setdefault(r["kind"], []).append(r["score"])
        modes = {}
        for r in rows: modes[r["coord_mode"]] = modes.get(r["coord_mode"], 0) + 1
        report["sets"][name] = {"n": len(rows), "mean_score": float(np.mean([r["score"] for r in rows])) if rows else None,
                                "by_kind": {k: {"n": len(v), "mean": float(np.mean(v))} for k, v in by_kind.items()},
                                "coord_modes": modes, "seconds": round(wall, 1),
                                "items_per_s": round(len(rows) / wall, 3) if wall > 0 else None,
                                "finish_reasons": {k: sum(1 for m in meta if m["finish_reason"] == k) for k in {m["finish_reason"] for m in meta}}}
        json.dump(rows, open(out / f"{name}_rows.json", "w", encoding="utf-8"), indent=1)
        json.dump(meta, open(out / f"{name}_vllm_meta.json", "w", encoding="utf-8"), indent=1)
        print(name, json.dumps(report["sets"][name]), flush=True)
    json.dump(report, open(out / "report.json", "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
