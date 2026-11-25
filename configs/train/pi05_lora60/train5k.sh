#!/bin/bash
# pi0.5 multi-task fine-tune, Cross-Bot coffee (Dhruv 2026-11-24 22:1x PT): LoRA r32/alpha64 on all 162 linear layers of the
# SigLIP vision tower; action expert (gemma_expert) + action/time projections fully trained (PEFT modules_to_save);
# PaliGemma language model frozen. 60% of each skill = 240 episodes (split_train60.json, same set used for the closed-loop test);
# delta-state arm actions (grippers absolute, quantile stats on the 240 eps, chunk 50). fp32 weights + bf16 autocast,
# gradient checkpointing, batch 16, 5000 steps, cosine 2.5e-5 -> 2.5e-6 with 500 warmup. Checkpoint every 1000.
cd ~/Dhruv/wt/northstar/tools/train/act_delta
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1   # gated PaliGemma tokenizer and pi05_base are cached; the Spark has no HF login
exec ~/Dhruv/envs/lerobot/bin/python train_act_delta.py --crossbot.val_episodes=$HOME/Dhruv/train/cmp_v1/pi05_lora60/val_heldout.json --crossbot.delta_stats=$HOME/Dhruv/train/cmp_v1/smolvla_lora60/delta_stats_train60_c50.json \
  --policy.path=lerobot/pi05_base '--rename_map={"observation.images.bird_eye": "observation.images.base_0_rgb", "observation.images.left_wrist": "observation.images.left_wrist_0_rgb", "observation.images.right_wrist": "observation.images.right_wrist_0_rgb"}' \
  --dataset.root=$HOME/Dhruv/data/crossbot-serve100-rgb-train --dataset.repo_id=dhruv1672/crossbot-serve100-rgb-train '--dataset.episodes=[0,1,2,3,8,9,10,11,12,13,14,15,24,25,26,27,36,37,38,39,40,41,42,43,44,45,46,47,52,53,54,55,72,73,74,75,84,85,86,87,96,97,98,99,100,101,102,103,104,105,106,107,108,109,110,111,112,113,114,115,116,117,118,119,124,125,126,127,132,133,134,135,136,137,138,139,140,141,142,143,144,145,146,147,152,153,154,155,160,161,162,163,164,165,166,167,172,173,174,175,184,185,186,187,196,197,198,199,200,201,202,203,204,205,206,207,216,217,218,219,220,221,222,223,240,241,242,243,244,245,246,247,248,249,250,251,256,257,258,259,260,261,262,263,264,265,266,267,268,269,270,271,276,277,278,279,280,281,282,283,284,285,286,287,288,289,290,291,304,305,306,307,308,309,310,311,312,313,314,315,316,317,318,319,324,325,326,327,332,333,334,335,336,337,338,339,340,341,342,343,352,353,354,355,356,357,358,359,360,361,362,363,368,369,370,371,372,373,374,375,376,377,378,379,380,381,382,383,384,385,386,387,388,389,390,391,396,397,398,399]' \
  --peft.method_type=LORA --peft.r=32 --peft.lora_alpha=64 '--peft.target_modules=model\.paligemma_with_expert\.paligemma\.model\.vision_tower\.encoder\.layers\.\d+\.(self_attn\.(q|k|v|out)_proj|mlp\.fc[12])' '--peft.full_training_modules=["gemma_expert","action_in_proj","action_out_proj","time_mlp_in","time_mlp_out"]' \
  --policy.gradient_checkpointing=true --policy.scheduler_warmup_steps=500 --policy.scheduler_decay_steps=5000 \
  --accelerator.mixed_precision=bf16 --dataset.eval_split=0.01 --eval_steps=1000 \
  --output_dir=$HOME/Dhruv/train/cmp_v1/pi05_lora60/run5k --steps=5000 --batch_size=16 --save_freq=1000 --num_workers=8 \
  --policy.push_to_hub=false --policy.device=cuda --trackio.enable=false --seed=0 --log_freq=50
