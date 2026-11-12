set -e
mkdir -p ~/.config/crossbot ~/.cache/vllm && chmod 700 ~/.config/crossbot
if [ ! -s ~/.config/crossbot/vllm.env ]; then umask 077; echo "VLLM_API_KEY=$(python3 -c 'import secrets;print(secrets.token_urlsafe(32))')" > ~/.config/crossbot/vllm.env; fi
chmod 600 ~/.config/crossbot/vllm.env
TS=$(tailscale ip -4 2>/dev/null | head -1); TS=${TS:-100.104.2.79}
docker rm -f crossbot-vllm >/dev/null 2>&1 || true
docker run -d --name crossbot-vllm --restart unless-stopped --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
  -p 127.0.0.1:8000:8000 -p $TS:8000:8000 -v $HOME/models:/models:ro -v $HOME/.cache/vllm:/root/.cache/vllm \
  --env-file $HOME/.config/crossbot/vllm.env nvcr.io/nvidia/vllm:26.10-py3 \
  vllm serve /models/Qwen3.5-35B-A3B-FP8 --served-model-name qwen3.5-35b-a3b --host 0.0.0.0 --port 8000 \
  --gpu-memory-utilization 0.45 --max-model-len 32768 --max-num-seqs 16 --enable-prefix-caching \
  --limit-mm-per-prompt '{"image":4}' --reasoning-parser qwen3
echo "started on 127.0.0.1:8000 and $TS:8000"
