#!/usr/bin/env bash
# Background: pull NVIDIA vLLM container and download models for Cross-Bot agents.
set -u
mkdir -p ~/models ~/Dhruv/xarm_bimanual/bridge/local/logs
LOG=~/Dhruv/xarm_bimanual/bridge/local/logs/vllm_setup.log
{
echo "[$(date -Is)] docker pull"
docker pull nvcr.io/nvidia/vllm:26.10-py3 && echo "[$(date -Is)] pull done"
for m in Qwen/Qwen3.5-35B-A3B-FP8 nvidia/Cosmos-Reason2-8B; do
  echo "[$(date -Is)] download $m"
  ~/.local/bin/uvx --from 'huggingface_hub[hf_xet]' hf download "$m" --local-dir ~/models/$(basename $m) && echo "[$(date -Is)] done $m" || echo "[$(date -Is)] FAILED $m"
done
echo "[$(date -Is)] all finished"
} >> "$LOG" 2>&1
