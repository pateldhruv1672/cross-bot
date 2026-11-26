"""
LoRA fine-tune of nvidia/Cosmos-Reason2-2B on the RoboPoint subset (robopoint_subset.json), RoboPoint recipe/format:
single-turn image+instruction -> point list "[(x, y), ...]" in [0,1] (or a short answer for the text_vqa slice).
Loss on assistant tokens only. Vision tower frozen; LoRA on the language model's attention and MLP projections.
bf16 LoRA (not 4-bit): the 2B model (4.9 GB bf16) fits a 16 GB RTX 5080 with gradient checkpointing, and avoids
quantization error. All settings come from a JSON config; the resolved config is saved next to the checkpoints.
"""
import argparse, json, math, os, random, time
from pathlib import Path
import torch
from PIL import Image
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForImageTextToText, AutoProcessor, get_cosine_schedule_with_warmup


def build(proc, row, images_root, max_pixels):
    img = Image.open(Path(images_root) / row["image"]).convert("RGB")
    s = math.sqrt(max_pixels / (img.width * img.height))
    if s < 1: img = img.resize((int(img.width * s), int(img.height * s)))
    q = next(c["value"] for c in row["conversations"] if c["from"] == "human").replace("<image>\n", "").replace("<image>", "")
    ans = next(c["value"] for c in row["conversations"] if c["from"] == "gpt")
    user = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]}]
    full = user + [{"role": "assistant", "content": [{"type": "text", "text": ans}]}]
    p_txt = proc.apply_chat_template(user, add_generation_prompt=True, tokenize=False)
    f_txt = proc.apply_chat_template(full, tokenize=False)
    enc = proc(text=[f_txt], images=[img], return_tensors="pt")
    n_prompt = proc(text=[p_txt], images=[img], return_tensors="pt")["input_ids"].shape[1]
    labels = enc["input_ids"].clone(); labels[:, :n_prompt] = -100
    enc["labels"] = labels
    return enc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); a = ap.parse_args()
    cfg = json.load(open(a.config, encoding="utf-8"))
    out = Path(cfg["output_dir"]); out.mkdir(parents=True, exist_ok=True)
    json.dump(cfg, open(out / "config_resolved.json", "w"), indent=2)
    torch.manual_seed(cfg["seed"]); rng = random.Random(cfg["seed"])
    proc = AutoProcessor.from_pretrained(cfg["model"])
    model = AutoModelForImageTextToText.from_pretrained(cfg["model"], torch_dtype=torch.bfloat16, device_map="cuda")
    model.config.use_cache = False
    for p in model.parameters(): p.requires_grad_(False)
    targets = r"model\.language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)"
    model = get_peft_model(model, LoraConfig(r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=cfg["lora_dropout"],
                                             target_modules=targets, bias="none", task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    sub = json.load(open(cfg["subset"], encoding="utf-8")); train, val = sub["train"], sub["val"][: cfg.get("val_rows", 200)]
    steps_per_epoch = len(train) // cfg["grad_accum"]
    total = cfg.get("max_steps") or int(steps_per_epoch * cfg["epochs"])
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg["lr"], weight_decay=0.0, betas=(0.9, 0.95))
    sch = get_cosine_schedule_with_warmup(opt, int(total * cfg["warmup_ratio"]), total)
    log = open(out / "log.jsonl", "a", encoding="utf-8")

    def evaluate():
        model.eval(); ls = []
        with torch.no_grad():
            for r in val:
                b = build(proc, r, cfg["images_root"], cfg["max_pixels"]).to("cuda")
                ls.append(model(**b).loss.item())
        model.train(); return sum(ls) / len(ls)

    model.train(); order = []; step = 0; t0 = time.time(); acc = 0.0
    ev = evaluate(); log.write(json.dumps({"step": 0, "val_loss": ev}) + "\n"); log.flush(); print("step 0 val", ev, flush=True)
    while step < total:
        if not order: order = list(range(len(train))); rng.shuffle(order)
        for _ in range(cfg["grad_accum"]):
            if not order: order = list(range(len(train))); rng.shuffle(order)
            b = build(proc, train[order.pop()], cfg["images_root"], cfg["max_pixels"]).to("cuda")
            loss = model(**b).loss / cfg["grad_accum"]; loss.backward(); acc += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sch.step(); opt.zero_grad(set_to_none=True); step += 1
        if step % cfg["log_every"] == 0:
            rec = {"step": step, "train_loss": acc / cfg["log_every"], "lr": sch.get_last_lr()[0], "s_per_step": (time.time() - t0) / step,
                   "gpu_gb": torch.cuda.max_memory_allocated() / 1e9}
            log.write(json.dumps(rec) + "\n"); log.flush(); print(rec, flush=True); acc = 0.0
        if step % cfg["eval_every"] == 0 or step == total:
            ev = evaluate(); log.write(json.dumps({"step": step, "val_loss": ev}) + "\n"); log.flush(); print("val", step, ev, flush=True)
        if step % cfg["save_every"] == 0 or step == total:
            model.save_pretrained(out / f"ckpt-{step:05d}")
    model.save_pretrained(out / "final"); print("DONE", flush=True)


if __name__ == "__main__":
    main()
