#!/usr/bin/env bash
# Separate vLLM server for Cosmos-Reason2-2B with the RoboPoint pointing LoRA, for batched evaluation
# (eval_pointing_vllm.py). It never touches the shared crossbot-cosmos container (8B, host port 8001).
#
#   tools/cosmos_pointing/vllm_server_2b.sh start    # refuses if the port is in use or the container exists
#   tools/cosmos_pointing/vllm_server_2b.sh wait     # block until /v1/models answers (default 15 min)
#   tools/cosmos_pointing/vllm_server_2b.sh status
#   tools/cosmos_pointing/vllm_server_2b.sh stop     # stops and removes only this container
#
# Served names: $SERVED_BASE (base model) and $LORA_NAME (base + adapter, selected per request by "model").
# The adapter is mounted from a small directory next to it (adapter_vllm/): the same adapter_model.safetensors
# (hard link, identical bytes, sha256 checked) with a copy of adapter_config.json whose target_modules is the
# plain module-name list (q/k/v/o/gate/up/down_proj) instead of PEFT's regex string; all other fields unchanged.
# These names occur only in the language model of Cosmos-Reason2 (Qwen3-VL), matching the regex the adapter was
# trained with. Memory: vLLM needs a budget for weights + KV cache (--gpu-memory-utilization / --kv-cache-memory-bytes);
# no cgroup or process memory cap is set. The model's generation_config.json defaults stay loaded (its eos ids);
# the client overrides every sampling field per request (greedy).
set -euo pipefail
CMD=${1:-status}
NAME=${NAME:-crossbot-cosmos2b-lora}
PORT=${PORT:-8012}
IMAGE=${IMAGE:-nvcr.io/nvidia/vllm:26.10-py3}
WORK=${WORK:-$HOME/Dhruv/cosmos_pointing}
MODEL_DIR=${MODEL_DIR:-$WORK/models/Cosmos-Reason2-2B}
ADAPTER_DIR=${ADAPTER_DIR:-$WORK/runs/lora_r32_robopoint25k/final}
ADAPTER_SHA=${ADAPTER_SHA:-b3e26862b5e4b35f8439aec122d3df6eaacb314249fd12531b11cdabb3afe864}
SERVED_BASE=${SERVED_BASE:-cosmos-reason2-2b}
LORA_NAME=${LORA_NAME:-robopoint}
MAX_SEQS=${MAX_SEQS:-64}
KV_BYTES=${KV_BYTES:-12884901888}
GPU_UTIL=${GPU_UTIL:-0.15}
CACHE=${CACHE:-$HOME/.cache/vllm-cosmos2b}
VADAPTER="$ADAPTER_DIR/../adapter_vllm"

prepare_adapter() {
  local got; got=$(sha256sum "$ADAPTER_DIR/adapter_model.safetensors" | cut -d' ' -f1)
  [ "$got" = "$ADAPTER_SHA" ] || { echo "adapter sha256 mismatch: $got"; exit 3; }
  mkdir -p "$VADAPTER"
  [ -e "$VADAPTER/adapter_model.safetensors" ] || ln "$ADAPTER_DIR/adapter_model.safetensors" "$VADAPTER/adapter_model.safetensors"
  python3 - "$ADAPTER_DIR/adapter_config.json" "$VADAPTER/adapter_config.json" <<'PY'
import json, re, sys
c = json.load(open(sys.argv[1]))
tm = c["target_modules"]
want = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
if isinstance(tm, str):
    # sanity: the regex must cover exactly these module names in language-model layers
    for m in want:
        part = "self_attn." + m if m.endswith(("q_proj", "k_proj", "v_proj", "o_proj")) else "mlp." + m
        assert re.fullmatch(tm, "model.language_model.layers.0." + part), m
    assert not re.fullmatch(tm, "model.visual.blocks.0.attn.qkv")
    c["target_modules"] = want
json.dump(c, open(sys.argv[2], "w"), indent=2)
PY
  local got2; got2=$(sha256sum "$VADAPTER/adapter_model.safetensors" | cut -d' ' -f1)
  [ "$got2" = "$ADAPTER_SHA" ] || { echo "linked adapter sha256 mismatch"; exit 3; }
}

case "$CMD" in
  start)
    if docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; then echo "container $NAME already exists"; exit 4; fi
    if ss -ltnH "( sport = :$PORT )" | grep -q .; then echo "port $PORT is in use"; exit 5; fi
    prepare_adapter
    mkdir -p "$CACHE"
    docker run -d --name "$NAME" --gpus all --ipc=host \
      -p 127.0.0.1:$PORT:8000 \
      -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
      -v "$MODEL_DIR":/models/Cosmos-Reason2-2B:ro \
      -v "$VADAPTER":/adapters/$LORA_NAME:ro \
      -v "$CACHE":/root/.cache/vllm \
      "$IMAGE" \
      vllm serve /models/Cosmos-Reason2-2B --served-model-name "$SERVED_BASE" \
        --host 0.0.0.0 --port 8000 --dtype bfloat16 \
        --enable-lora --max-lora-rank 32 --max-loras 1 --lora-modules "$LORA_NAME=/adapters/$LORA_NAME" \
        --max-model-len 8192 --max-num-seqs "$MAX_SEQS" --max-num-batched-tokens 16384 \
        --gpu-memory-utilization "$GPU_UTIL" --kv-cache-memory-bytes "$KV_BYTES" \
        --limit-mm-per-prompt '{"image":1,"video":0}'
    echo "started $NAME on 127.0.0.1:$PORT (served: $SERVED_BASE, $LORA_NAME)" ;;
  wait)
    for i in $(seq 1 ${WAIT_S:-900}); do
      if curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null; then curl -s "http://127.0.0.1:$PORT/v1/models"; echo; exit 0; fi
      docker ps --format '{{.Names}}' | grep -qx "$NAME" || { echo "container exited"; docker logs --tail 40 "$NAME" 2>&1; exit 6; }
      sleep 1
    done; echo "timeout"; exit 7 ;;
  status)
    docker ps -a --filter "name=^${NAME}$" --format '{{.Names}} {{.Status}} {{.Ports}}'
    curl -sf "http://127.0.0.1:$PORT/v1/models" && echo || echo "not answering on $PORT" ;;
  stop)
    docker ps -a --format '{{.Names}}' | grep -qx "$NAME" || { echo "no container $NAME"; exit 0; }
    docker stop "$NAME" >/dev/null && docker rm "$NAME" >/dev/null && echo "stopped $NAME" ;;
  *) echo "usage: $0 start|wait|status|stop"; exit 2 ;;
esac
