"""Replay saved planner prompts (planner_calls/*.txt) through the core planner client, several seeds each, concurrently.
Acceptance check for the planner decoding: every call must end with finish_reason 'stop' and a parsed answer.
    python tools/agents/replay_planner_calls.py --prompts DIR --out DIR --seeds 1 2 3 --workers 6
Writes one JSON per call (meta without the long texts) + the reasoning, then summary.json, table.md and DONE."""
import argparse, json, re, sys, time, traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from crossbot.agents.team.core.planner import QwenPlanner  # noqa: E402

SEP = re.compile(r"\n\n===== (META|REPLY) =====\n")


def prompt_of(text: str) -> str:
    m = SEP.search(text)
    return text[:m.start()] if m else text


def key_of(prompt: str) -> str:
    tail = prompt[prompt.rfind("Answer with ONLY"):] if "Answer with ONLY" in prompt else prompt[-1500:]
    for k in ("plan", "skill", "offers", "claim"):
        if f'"{k}"' in tail:
            return k
    return "plan"


def one(path: Path, seed: int, out: Path):
    tag = f"{path.parent.name}__{path.stem}__s{seed}"
    dst = out / (tag + ".json")
    if dst.exists():
        return json.loads(dst.read_text())
    prompt = prompt_of(path.read_text(encoding="utf-8"))
    key = key_of(prompt)
    p = QwenPlanner()
    rec = {"source": path.parent.name, "prompt": path.name, "seed": seed, "key": key}
    try:
        o, txt, dt = p.ask_json(prompt, key=key, seed=seed)
        m = p.last_meta
        (out / (tag + ".reasoning.txt")).write_text(m.get("reasoning_content") or "", encoding="utf-8")
        val = (o or {}).get(key)
        step = None
        if key == "plan" and isinstance(val, list):
            step = [{k: s.get(k) for k in ("skill", "params", "arm")} for s in val if isinstance(s, dict)][:3]
        elif o:
            step = {k: o.get(k) for k in (key, "params") if k in o}
        rec.update({k: m.get(k) for k in ("finish_reason", "prompt_tokens", "completion_tokens", "reasoning_tokens", "latency_s",
                                          "first_token_s", "structured", "repetition", "fallback")})
        rec.update({"parsed": o is not None, "answer": step, "answer_text": (m.get("content") or "")[:2000]})
    except Exception as e:
        rec.update({"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1500:]})
    rec["ok"] = rec.get("finish_reason") == "stop" and bool(rec.get("parsed"))
    dst.write_text(json.dumps(rec, indent=1, default=str))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", nargs="*", type=int, default=[1, 2, 3]); ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(a.prompts).glob("*/*.txt"))
    jobs = [(f, s) for f in files for s in a.seeds]
    t0 = time.time(); recs = []
    (out / "progress.json").write_text(json.dumps({"total": len(jobs), "done": 0, "started": t0}))
    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(one, f, s, out) for f, s in jobs]
        for fu in as_completed(futs):
            recs.append(fu.result())
            (out / "progress.json").write_text(json.dumps({"total": len(jobs), "done": len(recs), "ok": sum(r["ok"] for r in recs),
                                                           "elapsed_s": round(time.time() - t0)}))
    recs.sort(key=lambda r: (r["source"], r["prompt"], r["seed"]))
    summ = {"calls": len(recs), "ok": sum(r["ok"] for r in recs), "finish": {}, "repetition_flags": sum(1 for r in recs if (r.get("repetition") or {}).get("flag")),
            "fallbacks": sum(1 for r in recs if r.get("fallback")), "errors": sum(1 for r in recs if r.get("error")), "wall_s": round(time.time() - t0)}
    for r in recs:
        summ["finish"][str(r.get("finish_reason"))] = summ["finish"].get(str(r.get("finish_reason")), 0) + 1
    lat = sorted(r["latency_s"] for r in recs if r.get("latency_s"))
    if lat:
        summ["latency_s"] = {"median": lat[len(lat) // 2], "max": lat[-1]}
    rt = sorted(r["reasoning_tokens"] for r in recs if r.get("reasoning_tokens"))
    if rt:
        summ["reasoning_tokens"] = {"median": rt[len(rt) // 2], "max": rt[-1]}
    (out / "summary.json").write_text(json.dumps({"summary": summ, "calls": recs}, indent=1, default=str))
    rows = ["| source | prompt | seed | latency s | reasoning tok | finish | parsed | step |", "|---|---|---|---|---|---|---|---|"]
    for r in recs:
        st = r.get("answer")
        st = json.dumps(st[0] if isinstance(st, list) and st else st, default=str)[:90] if st is not None else (r.get("error") or "")[:90]
        rows.append(f"| {r['source']} | {r['prompt']} | {r['seed']} | {r.get('latency_s')} | {r.get('reasoning_tokens')} | {r.get('finish_reason')} | {r.get('parsed')} | {st} |")
    (out / "table.md").write_text("\n".join(rows))
    (out / "DONE").write_text(json.dumps(summ))
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
