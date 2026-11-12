#!/usr/bin/env bash
LOG=~/Dhruv/xarm_bimanual/bridge/local/logs/model_download.log
{
for m in Qwen/Qwen3.5-35B-A3B-FP8 nvidia/Cosmos-Reason2-8B; do
  echo "[$(date -Is)] download $m"
  ~/.local/bin/uvx --from 'huggingface_hub[hf_xet]' hf download "$m" --local-dir ~/models/$(basename $m) && echo "[$(date -Is)] done $m" || echo "[$(date -Is)] FAILED $m"
done
} >> "$LOG" 2>&1
