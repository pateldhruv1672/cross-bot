# LLM / VLM serving (DGX Spark, vLLM)

| | |
|---|---|
| Server | NVIDIA vLLM container `nvcr.io/nvidia/vllm:26.10-py3`, Docker `crossbot-vllm`, restart unless-stopped (`tools/vllm/serve_qwen.sh`) |
| Model | `Qwen/Qwen3.5-35B-A3B-FP8` (Apache-2.0; mixture of experts, ~3B active; text + images), served as `qwen3.5-35b-a3b` |
| Endpoint | `http://100.104.2.79:8000/v1` (Tailscale) and `http://127.0.0.1:8000/v1` on the Spark; OpenAI-compatible |
| Auth | Bearer API key; Spark `~/.config/crossbot/vllm.env` (VLLM_API_KEY), laptop `~/.crossbot/vllm.env` (CROSSBOT_VLM_*). Not in git. No key -> 401 |
| Memory | `--gpu-memory-utilization 0.45` (34.5 GiB weights + KV cache); max context 32k; up to 4 images per request |
| Client | `crossbot.vlm.OpenAICompatibleVLM()` reads the key files; JSON mode, thinking off by default |

Measured 2026-11-11: from the laptop over Tailscale, 400 tokens in 8.5 s (about 47 tokens/s end to end); a 320x240
image request in 2.0 s, objects and colours correct, pointed centre off by 11 px / 8 px.
Live agent test (G1 planner on the symbolic coffee lab, real model): first run looped because prompts showed fact ids
not entity ids and the robot's own pose was missing; after the fixes (entity ids in memory text, self-state line,
"near" relation) G1 completed fetch-carry-place in 5 actions with 6-14 s per planning call, and returned an empty plan
with evidence. Open issue: the model repeated a failing action six times in an earlier run despite the prompt rule;
retry suppression should be enforced in code. The symbolic lab accepted placing the tray on a chair.

Second model planned: `nvidia/Cosmos-Reason2-8B` (physical reasoning). Download blocked: the Hugging Face account
must accept NVIDIA's license on the model page first.
