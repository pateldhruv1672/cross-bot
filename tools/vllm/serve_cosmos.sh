#!/usr/bin/env bash
# Serve NVIDIA Cosmos-Reason2-8B (BF16, Qwen3-VL-8B architecture) as a SECOND, optional vLLM endpoint
# next to the default Qwen3.5 server (crossbot-vllm, port 8000). Never touches crossbot-vllm.
#
#   tools/vllm/serve_cosmos.sh            start (or restart our own crossbot-cosmos container)
#   tools/vllm/serve_cosmos.sh stop       stop and remove our container
#
# Memory budget on the DGX Spark (121 GiB unified memory shared with Qwen and headless Isaac checks):
#   weights ~16.3 GiB BF16 + explicit KV cache COSMOS_KV_GIB (default 4 GiB, ~28k tokens) + activations/CUDA graphs
#   => ~23-25 GiB resident. --gpu-memory-utilization only gates the startup free-memory check here,
#   because --kv-cache-memory-bytes fixes the KV size explicitly.
# Flags follow github.com/nvidia-cosmos/cosmos-reason2 "Online Serving": max-model-len 8192-16384,
# --reasoning-parser qwen3, video num_frames -1 so clients can choose fps (card recommends fps=4, max_tokens>=4096).
set -euo pipefail
NAME=crossbot-cosmos
LABEL=crossbot.owner=tools/vllm/serve_cosmos.sh
IMAGE=${COSMOS_IMAGE:-nvcr.io/nvidia/vllm:26.10-py3}
PORT=${COSMOS_PORT:-8001}
MAX_LEN=${COSMOS_MAX_LEN:-16384}
KV_GIB=${COSMOS_KV_GIB:-4}
UTIL=${COSMOS_UTIL:-0.22}
NEED_GIB=${COSMOS_MIN_AVAILABLE_GIB:-30}
MODEL_DIR=$HOME/models/Cosmos-Reason2-8B
ENVF=$HOME/.config/crossbot/vllm.env   # shared VLLM_API_KEY; passed via --env-file, never on argv

ours() { [ "$(docker inspect -f '{{index .Config.Labels "crossbot.owner"}}' $NAME 2>/dev/null || true)" = "tools/vllm/serve_cosmos.sh" ]; }

if [ "${1:-start}" = "stop" ]; then
  if docker inspect $NAME >/dev/null 2>&1; then
    ours || { echo "refusing: $NAME exists but was not created by this script" >&2; exit 2; }
    docker rm -f $NAME >/dev/null; echo "stopped $NAME"
  else echo "$NAME not running"; fi
  exit 0
fi

[ -s "$ENVF" ] || { echo "missing $ENVF (create it with tools/vllm/serve_qwen.sh)" >&2; exit 2; }
ls "$MODEL_DIR"/model-*.safetensors >/dev/null 2>&1 || { echo "weights missing in $MODEL_DIR" >&2; exit 2; }
if docker inspect $NAME >/dev/null 2>&1; then
  ours || { echo "refusing: $NAME exists but was not created by this script" >&2; exit 2; }
  docker rm -f $NAME >/dev/null
fi
AVAIL=$(awk '/MemAvailable/ {printf "%d", $2/1048576}' /proc/meminfo)
if [ "$AVAIL" -lt "$NEED_GIB" ]; then
  echo "refusing: only ${AVAIL} GiB available, need ${NEED_GIB} GiB (Qwen and simulator checks share this memory)" >&2; exit 3
fi
TS=$(tailscale ip -4 2>/dev/null | head -1); TS=${TS:-100.104.2.79}
KV_BYTES=$((KV_GIB * 1024 * 1024 * 1024))
mkdir -p ~/.cache/vllm
docker run -d --name $NAME --label $LABEL --restart unless-stopped --gpus all --ipc=host \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -p 127.0.0.1:$PORT:8000 -p $TS:$PORT:8000 \
  -v $HOME/models:/models:ro -v $HOME/.cache/vllm:/root/.cache/vllm \
  --env-file "$ENVF" "$IMAGE" \
  vllm serve /models/Cosmos-Reason2-8B --served-model-name cosmos-reason2-8b --host 0.0.0.0 --port 8000 \
  --dtype bfloat16 --max-model-len $MAX_LEN --max-num-seqs 4 --max-num-batched-tokens 8192 \
  --gpu-memory-utilization $UTIL --kv-cache-memory-bytes $KV_BYTES \
  --limit-mm-per-prompt '{"image":4,"video":1}' --mm-processor-cache-gb 1 \
  --media-io-kwargs '{"video": {"num_frames": -1}}' --reasoning-parser qwen3 >/dev/null
echo "started $NAME on 127.0.0.1:$PORT and $TS:$PORT (model cosmos-reason2-8b, max_len $MAX_LEN, kv ${KV_GIB} GiB)"
