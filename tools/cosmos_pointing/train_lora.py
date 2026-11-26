"""
LoRA/QLoRA SFT of nvidia/Cosmos-Reason2-2B on a RoboPoint-format pointing subset (robopoint_subset.json from
prepare_robopoint_subset.py), following NVIDIA's own TRL SFT recipe (nvidia-cosmos/cosmos-reason2
examples/notebooks/trl_sft.py) adapted for a single 16 GB RTX 5080.

Answer format matches RoboPoint exactly: a list of (x, y) tuples normalized to [0, 1], e.g.
"[(0.461, 0.527), (0.498, 0.521)]". Config is a single YAML/JSON (train_config.json) so the run is reproducible
and sweepable (LoRA rank/alpha, learning rate, steps) without editing this file.
"""
import argparse, json, os
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

MODEL_ID = "nvidia/Cosmos-Reason2-2B"


def load_config(path):
    return json.load(open(path, encoding="utf-8"))


def build_example(item, images_root):
    img_path = str(Path(images_root) / item["image"])
    convo = item["conversations"]
    human = next(c["value"] for c in convo if c["from"] == "human").replace("<image>\n", "").replace("<image>", "")
    gpt = next(c["value"] for c in convo if c["from"] == "gpt")
    messages = [
        {"role": "user", "content": [{"type": "image", "image": img_path}, {"type": "text", "text": human}]},
        {"role": "assistant", "content": [{"type": "text", "text": gpt}]},
    ]
    return {"messages": messages}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset-json", default="robopoint_subset.json")
    ap.add_argument("--images-root", default="images")
    ap.add_argument("--config", default="train_config.json")
    ap.add_argument("--output-dir", default="runs/cosmos_pointing_lora")
    args = ap.parse_args()

    cfg = load_config(args.config)
    subset = json.load(open(args.subset_json, encoding="utf-8"))

    train_ds = Dataset.from_list([build_example(it, args.images_root) for it in subset["train"]])
    val_ds = Dataset.from_list([build_example(it, args.images_root) for it in subset["val"]])

    bnb_config = None
    if cfg.get("quant", "qlora") == "qlora":
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
        )

    processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID, quantization_config=bnb_config, torch_dtype=torch.bfloat16,
        device_map="auto", trust_remote_code=True, attn_implementation="eager",
    )
    if bnb_config is not None:
        model = prepare_model_for_kbit_training(model)

    lora_cfg = LoraConfig(
        r=cfg.get("lora_r", 16), lora_alpha=cfg.get("lora_alpha", 32),
        lora_dropout=cfg.get("lora_dropout", 0.05), bias="none",
        target_modules=cfg.get("target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"]),
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    sft_config = SFTConfig(
        output_dir=args.output_dir,
        per_device_train_batch_size=cfg.get("batch_size", 1),
        gradient_accumulation_steps=cfg.get("grad_accum", 8),
        num_train_epochs=cfg.get("epochs", 2),
        learning_rate=cfg.get("lr", 1e-4),
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=cfg.get("eval_steps", 100),
        save_steps=cfg.get("save_steps", 200),
        save_total_limit=3,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        report_to=["none"],
        remove_unused_columns=False,
        dataset_kwargs={"skip_prepare_dataset": True},
    )

    trainer = SFTTrainer(
        model=model, args=sft_config, train_dataset=train_ds, eval_dataset=val_ds,
        processing_class=processor,
    )
    trainer.train()
    trainer.save_model(args.output_dir)
    processor.save_pretrained(args.output_dir)
    with open(Path(args.output_dir) / "train_config_used.json", "w") as f:
        json.dump(cfg, f, indent=2)


if __name__ == "__main__":
    main()
