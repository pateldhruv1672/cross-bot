"""
Pointing evaluation for Cosmos-Reason2-2B (base or base+LoRA). Metric (RoboPoint): fraction of predicted points that
fall inside the ground-truth region mask, averaged over questions; a reply with no parsable point scores 0.

Sets:
  where2place : RoboPoint's own benchmark (wentao-yuan/where2place, Apache-2.0): 100 images + region masks.
  behavior    : BEHAVIOR-1K eval set from build_behavior_eval.py (unseen domain; masks from instance segmentation).
  coffee      : optional manifest in the same format (our sim recordings).

Coordinates: the prompt asks for RoboPoint's [0,1] format. Base Cosmos-Reason2 (Qwen3-VL) tends to answer in its own
0-1000 convention; a reply whose values are all <=1 is read as [0,1], otherwise as 0-1000. Both conventions are logged
(`coord_mode`) so the base model is not scored zero just for its native format.
"""
import argparse, ast, json, re, time
from pathlib import Path
import numpy as np, torch
from PIL import Image, ImageDraw
from transformers import AutoModelForImageTextToText, AutoProcessor

SUFFIX = (" Your answer should be formatted as a list of tuples, i.e. [(x1, y1), (x2, y2), ...], where each tuple contains "
          "the x and y coordinates of a point satisfying the conditions above. The coordinates should be between 0 and 1, "
          "indicating the normalized pixel locations of the points in the image.")


def parse(text):
    nums = re.findall(r"\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)", text)
    pts = [(float(a), float(b)) for a, b in nums]
    if not pts:  # also accept [x, y] lists / point_2d dicts
        pts = [(float(a), float(b)) for a, b in re.findall(r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]", text)]
    if not pts: return [], "none"
    if all(0 <= x <= 1 and 0 <= y <= 1 for x, y in pts): return pts, "unit"
    return [(x / 1000.0, y / 1000.0) for x, y in pts], "k1000"


def score(pts, mask):
    if not pts: return 0.0
    H, W = mask.shape; hit = 0
    for x, y in pts:
        xi, yi = int(np.clip(x * W, 0, W - 1)), int(np.clip(y * H, 0, H - 1)); hit += bool(mask[yi, xi])
    return hit / len(pts)


def overlay(img_path, mask, pts, out):
    im = Image.open(img_path).convert("RGB"); W, H = im.size
    g = Image.new("RGB", im.size, (0, 200, 0)); m = Image.fromarray((mask * 120).astype(np.uint8)).resize(im.size)
    im = Image.composite(g, im, m); d = ImageDraw.Draw(im)
    for x, y in pts: d.ellipse([x * W - 6, y * H - 6, x * W + 6, y * H + 6], fill=(230, 20, 20), outline=(255, 255, 255))
    out.parent.mkdir(parents=True, exist_ok=True); im.save(out)


def load_sets(a):
    sets = {}
    if a.where2place:
        root = Path(a.where2place); qs = [json.loads(l) for l in open(root / "point_questions.jsonl", encoding="utf-8")]
        sets["where2place"] = [{"image": str(root / "images" / q["image"]), "mask": str(next(p for p in [root / "masks" / q["image"].replace(".jpg", ".png"), root / "masks" / q["image"]] if p.exists())),
                                "question": q["text"], "kind": "free_space"} for q in qs]
    if a.behavior:
        man = json.load(open(a.behavior, encoding="utf-8")); sets["behavior"] = man["items"]
    if a.coffee and Path(a.coffee).exists():
        sets["coffee"] = json.load(open(a.coffee, encoding="utf-8"))["items"]
    return sets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/Cosmos-Reason2-2B"); ap.add_argument("--lora", default=None)
    ap.add_argument("--where2place", default=None); ap.add_argument("--behavior", default=None); ap.add_argument("--coffee", default=None)
    ap.add_argument("--out", required=True); ap.add_argument("--overlays", type=int, default=24); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    proc = AutoProcessor.from_pretrained(a.model)
    model = AutoModelForImageTextToText.from_pretrained(a.model, torch_dtype=torch.bfloat16, device_map="cuda")
    if a.lora:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.lora)
    model.eval(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    report = {"model": a.model, "lora": a.lora, "sets": {}}
    for name, items in load_sets(a).items():
        if a.limit: items = items[: a.limit]
        rows = []; t0 = time.time()
        for i, it in enumerate(items):
            q = it["question"].strip()
            if "tuples" not in q: q = q + SUFFIX
            msgs = [{"role": "user", "content": [{"type": "image", "image": it["image"]}, {"type": "text", "text": q}]}]
            inp = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt").to("cuda")
            with torch.no_grad():
                o = model.generate(**inp, max_new_tokens=256, do_sample=False)
            txt = proc.decode(o[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
            pts, mode = parse(txt)
            mask = np.array(Image.open(it["mask"]).convert("L")) > 127
            s = score(pts, mask)
            rows.append({"i": i, "kind": it.get("kind"), "question": it["question"], "image": it["image"], "raw": txt[-400:],
                         "points": pts, "coord_mode": mode, "score": s})
            if i < a.overlays: overlay(it["image"], mask, pts, out / "overlays" / f"{name}_{i:03d}.png")
        by_kind = {}
        for r in rows: by_kind.setdefault(r["kind"], []).append(r["score"])
        modes = {}
        for r in rows: modes[r["coord_mode"]] = modes.get(r["coord_mode"], 0) + 1
        report["sets"][name] = {"n": len(rows), "mean_score": float(np.mean([r["score"] for r in rows])) if rows else None,
                                "by_kind": {k: {"n": len(v), "mean": float(np.mean(v))} for k, v in by_kind.items()},
                                "coord_modes": modes, "seconds": round(time.time() - t0, 1)}
        json.dump(rows, open(out / f"{name}_rows.json", "w", encoding="utf-8"), indent=1)
        print(name, json.dumps(report["sets"][name]), flush=True)
    json.dump(report, open(out / "report.json", "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
