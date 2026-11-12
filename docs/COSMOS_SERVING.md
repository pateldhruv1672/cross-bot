# Cosmos-Reason2-8B: optional second-opinion physical reasoner

Qwen3.5-35B-A3B-FP8 (`crossbot-vllm`, port 8000, `crossbot/vlm.py`) stays the default VLM for the agents.
NVIDIA Cosmos-Reason2-8B runs next to it as a **second, opt-in** endpoint for physical common-sense checks
(will this grasp crush the object, is this motion safe, what happens next in this clip). Nothing switches to it implicitly.

| | |
|---|---|
| Model | `nvidia/Cosmos-Reason2-8B` (Qwen3-VL-8B architecture, BF16, 8.77 B params), NVIDIA Open Model License (gated; accepted by the user on Hugging Face 2026-11-11) |
| Weights | Spark `~/models/Cosmos-Reason2-8B`, 4 safetensors shards, 17,546,598,900 bytes on disk, 750 tensors all present |
| Container | `crossbot-cosmos`, image `nvcr.io/nvidia/vllm:26.10-py3` (vLLM 0.31.0), labelled `crossbot.owner=tools/vllm/serve_cosmos.sh` |
| Endpoint | `http://127.0.0.1:8001/v1` on the Spark, `http://100.104.2.79:8001/v1` over Tailscale; served model name `cosmos-reason2-8b` |
| Auth | Same `VLLM_API_KEY` as Qwen, from `~/.config/crossbot/vllm.env` via `--env-file` (never on argv). Requests without it get 401 |
| Laptop config | `~/.crossbot/cosmos.env` (`CROSSBOT_COSMOS_BASE_URL`, `CROSSBOT_COSMOS_MODEL`, `CROSSBOT_COSMOS_API_KEY`), ACL: only the user |

## Start / stop

```bash
tools/vllm/serve_cosmos.sh        # refuses if < 30 GiB MemAvailable (COSMOS_MIN_AVAILABLE_GIB) or if a foreign crossbot-cosmos exists
tools/vllm/serve_cosmos.sh stop   # removes only the container this script created
```
Startup takes about 3.5 minutes (weights 26 s, torch.compile + CUDA graphs ~2 min). `--restart unless-stopped` brings it back after a reboot.

## Flags and why

Taken from the cosmos-reason2 repo "Online Serving" section and the model card:
- `--max-model-len 16384` (repo recommends 8192-16384), `--reasoning-parser qwen3` (splits `<think>` into `message.reasoning`),
  `--media-io-kwargs '{"video": {"num_frames": -1}}'` so a request can set `mm_processor_kwargs.fps` (card: use fps 4).
- Prompt suffix from the card: answer as `<think>…</think>` then the final answer; `max_tokens` 4096 recommended so long reasoning is not cut.
- `--limit-mm-per-prompt '{"image":4,"video":1}'`, `--max-num-seqs 4`, `--max-num-batched-tokens 8192`, `--mm-processor-cache-gb 1`.
- `generation_config.json` overrides sampling defaults (temperature 0.7, top_p 0.8, top_k 20); the client sends temperature 0.6.

## Memory budget (121 GiB unified memory, shared)

`--kv-cache-memory-bytes` (4 GiB) fixes the KV cache, so vLLM skips memory profiling and `--gpu-memory-utilization` is not used to size it.
Measured at startup: weights 16.79 GiB + KV 4.0 GiB (29,120 tokens, 1.78 concurrent 16k-token requests) + CUDA graphs 1.23 GiB,
about 22 GiB plus a few GiB of host-side process memory. Qwen keeps its 0.45 fraction (~54 GiB). With both servers and three headless
Isaac checks running, MemAvailable was about 22 GiB. If simulators need more room, stop Cosmos first (`serve_cosmos.sh stop`); never Qwen.

## Client

```python
from crossbot.cosmos import CosmosReasoner
c = CosmosReasoner()                       # reads ~/.crossbot/cosmos.env or Spark vllm.env
r = c.ask("Will this grasp crush the cup?", images=["wrist.png"])
r.answer, r.reasoning                       # reasoning comes from the qwen3 parser
c.json(prompt, images)                      # same interface as OpenAICompatibleVLM.json, for explicit opt-in
c.ask("What happens next?", video_url="https://…/clip.mp4", fps=4)
```
Tests: `pytest tests/test_cosmos_client.py` (offline); `CROSSBOT_COSMOS_LIVE=1` adds a live endpoint test.

## Verified 2026-11-11 (server smoke tests only)

| Check | Result |
|---|---|
| `/health` Spark and laptop | 200 / 200 |
| No key | 401 (Spark and laptop) |
| Text, Spark local (cup at table edge) | 683 completion tokens (468 reasoning) in 68.2 s, finish `stop`, plausible answer |
| Image, Spark local (sim bird's-eye frame) | 461 prompt / 313 completion tokens in 50.5 s; description not checked against the frame |
| Text, laptop over Tailscale (egg in gripper) | 424 completion tokens in 55.8 s, reasoning split correctly |
| Image, laptop (synthetic red square left, blue circle right) | correct in 14.6 s, 125 completion tokens |
| Qwen on 8000 | still healthy, untouched |

Decode speed was about 8-10 tokens/s while Qwen and three headless Isaac checks shared the GB10's memory bandwidth
(BF16 8B weights put the ceiling near 15 tokens/s on this machine). A reasoned answer therefore takes 15-70 s: fine for
offline or deliberate second opinions, too slow for a control loop.

## Not established

- Robotics task value: no evaluation on our scenes, tasks or failure cases. Server smoke tests say nothing about task performance.
- Video input path (fps 4) is configured but not exercised yet.
- No FP8/NVFP4 variant tried; that would roughly halve weights and raise decode speed but changes the model the card benchmarked.
