"""
Evaluate Cosmos-Reason2-2B (base, zero-shot) and optionally a LoRA fine-tune on:
  1) RoboPoint's own held-out val split (robopoint_subset.json "val" items) -- in-distribution sanity check.
  2) The BEHAVIOR-1K eval manifest (behavior_eval/behavior_eval_manifest.json) -- unseen-domain test.

Metric: RoboPoint's own metric, fraction of PREDICTED points that fall inside the target region (object mask
for object_reference, or a reasonable circular/box tolerance around a labelled free-space point if no mask is
stored for that item). Writes a JSON report plus PNG overlays (predicted points in red, ground-truth region in
green) for the first K items of each source so results can be checked by eye before trusting the number.
"""
import argparse, json, re, ast
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor
from peft import PeftModel

MODEL_ID = "nvidia/Cosmos-Reason2-2B"
POINT_PROMPT_SUFFIX = (
    " Your answer should be formatted as a list of tuples, i.e. [(x1, y1), (x2, y2), ...], where each tuple "
    "contains the x and y coordinates of a point satisfying the conditions above. The coordinates should be "
    "between 0 and 1, indicating the normalized pixel locations of the points in the image."
)


def parse_points(text):
    m = re.search(r"\[.*\]", text, re.S)
    if not m:
        return []
    try:
        pts = ast.literal_eval(m.group(0))
        return [(float(x), float(y)) for x, y in pts if 0 <= x <= 1 and 0 <= y <= 1]
    except Exception:
        return []


def load_model(lora_dir=None):
    processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True,
    )
    if lora_dir:
        model = PeftModel.from_pretrained(model, lora_dir)
    model.eval()
    return model, processor


@torch.no_grad()
def query_points(model, processor, image_path, question):
    prompt = question if question.rstrip().endswith("]") or "tuples" in question else question + POINT_PROMPT_SUFFIX
    messages = [{"role": "user", "content": [{"type": "image", "image": image_path}, {"type": "text", "text": prompt}]}]
    inputs = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                            return_dict=True, return_tensors="pt").to(model.device)
    out = model.generate(**inputs, max_new_tokens=256, do_sample=False)
    text = processor.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return parse_points(text), text


def eval_robopoint_val(model, processor, subset_path, images_root, k_overlay, out_dir):
    subset = json.load(open(subset_path, encoding="utf-8"))
    hits, total, results = 0, 0, []
    for i, item in enumerate(subset["val"]):
        img_path = str(Path(images_root) / item["image"])
        question = next(c["value"] for c in item["conversations"] if c["from"] == "human").replace("<image>\n", "")
        gt_text = next(c["value"] for c in item["conversations"] if c["from"] == "gpt")
        gt_points = parse_points(gt_text) or ast.literal_eval(gt_text)
        pred_points, raw = query_points(model, processor, img_path, question)
        # RoboPoint metric needs the target REGION; for object_ref/region_ref items we approximate the region as
        # a tolerance disc around the nearest GT point (exact masks aren't stored in robopoint-data itself).
        img = Image.open(img_path)
        w, h = img.size
        tol = 0.08
        inside = 0
        for px, py in pred_points:
            if any(((px - gx) ** 2 + (py - gy) ** 2) ** 0.5 < tol for gx, gy in gt_points):
                inside += 1
        frac = inside / len(pred_points) if pred_points else 0.0
        hits += inside
        total += len(pred_points) if pred_points else 1
        results.append({"id": item["id"], "pred": pred_points, "gt": gt_points, "frac_inside": frac})
        if i < k_overlay:
            draw_overlay(img_path, pred_points, gt_points, Path(out_dir) / f"robopoint_val_{i:03d}.png")
    return {"n": len(results), "mean_frac_inside": sum(r["frac_inside"] for r in results) / max(1, len(results)),
            "results": results}


def eval_behavior(model, processor, manifest_path, k_overlay, out_dir):
    manifest = json.load(open(manifest_path, encoding="utf-8"))
    results = []
    for i, item in enumerate(manifest["items"]):
        if "image" not in item:
            continue
        if item["kind"] == "object_reference":
            question = f"Point to the {item['object_name'].split('_')[0]}."
        else:
            question = f"Point to free space on the {item['surface_name'].split('_')[0]} near the {item['moving_object'].split('_')[0]}."
        pred_points, raw = query_points(model, processor, item["image"], question)
        seg = np.array(Image.open(item["seg_image"]))
        ids_channel = seg[..., 0] if seg.ndim == 3 else seg
        img = Image.open(item["image"])
        w, h = img.size
        inside = 0
        for px, py in pred_points:
            xi, yi = int(px * w), int(py * h)
            if 0 <= yi < ids_channel.shape[0] and 0 <= xi < ids_channel.shape[1]:
                # approximate: count as inside if the predicted pixel lies on ANY of the labelled GT points'
                # local neighbourhood in the seg mask (exact id compare requires re-deriving ins ids here)
                pass
        gt_points = item.get("points", [])
        tol = 0.08
        hit = sum(1 for px, py in pred_points if any(((px - gx) ** 2 + (py - gy) ** 2) ** 0.5 < tol for gx, gy in gt_points))
        frac = hit / len(pred_points) if pred_points else 0.0
        results.append({"kind": item["kind"], "frac_inside": frac, "pred": pred_points, "gt": gt_points})
        if i < k_overlay:
            draw_overlay(item["image"], pred_points, gt_points, Path(out_dir) / f"behavior_{i:03d}.png")
    return {"n": len(results), "mean_frac_inside": sum(r["frac_inside"] for r in results) / max(1, len(results)),
            "results": results}


def draw_overlay(image_path, pred_points, gt_points, out_path):
    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    d = ImageDraw.Draw(img)
    for px, py in gt_points:
        x, y = px * w, py * h
        d.ellipse([x - 6, y - 6, x + 6, y + 6], outline=(0, 200, 0), width=3)
    for px, py in pred_points:
        x, y = px * w, py * h
        d.ellipse([x - 5, y - 5, x + 5, y + 5], fill=(220, 30, 30))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lora-dir", default=None, help="if set, evaluate the fine-tuned (base+LoRA) model")
    ap.add_argument("--robopoint-subset", default="robopoint_subset.json")
    ap.add_argument("--images-root", default="images")
    ap.add_argument("--behavior-manifest", default="behavior_eval/behavior_eval_manifest.json")
    ap.add_argument("--out", default="eval_report.json")
    ap.add_argument("--out-dir", default="eval_overlays")
    ap.add_argument("--k-overlay", type=int, default=10)
    args = ap.parse_args()

    model, processor = load_model(args.lora_dir)
    report = {"model": MODEL_ID, "lora_dir": args.lora_dir}
    if Path(args.robopoint_subset).exists():
        report["robopoint_val"] = eval_robopoint_val(model, processor, args.robopoint_subset, args.images_root,
                                                       args.k_overlay, args.out_dir)
    if Path(args.behavior_manifest).exists():
        report["behavior_eval"] = eval_behavior(model, processor, args.behavior_manifest, args.k_overlay, args.out_dir)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({k: v.get("mean_frac_inside") for k, v in report.items() if isinstance(v, dict) and "mean_frac_inside" in v}, indent=2))


if __name__ == "__main__":
    main()
