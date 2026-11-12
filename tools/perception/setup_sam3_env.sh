#!/usr/bin/env bash
# Isolated SAM 3 environment for crossbot/perception (does not touch Isaac Sim or .venv_crossbot).
# Weights are gated: the HF account must already have access; the token comes from the environment (HF_TOKEN).
set -euo pipefail
SAM3_COMMIT=f92a5efc4001ebfe9d050d43e61f6fb10e02d73c
ENV=${SAM3_ENV:-$HOME/Dhruv/envs/sam3}
SRC=${SAM3_SRC:-$HOME/Dhruv/third_party/sam3}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
mkdir -p "$(dirname "$SRC")" "$(dirname "$ENV")"
[ -d "$SRC/.git" ] || git clone -q https://github.com/facebookresearch/sam3 "$SRC"
git -C "$SRC" fetch -q origin && git -C "$SRC" checkout -q "$SAM3_COMMIT"
[ -x "$ENV/bin/python" ] || uv venv --python 3.12 "$ENV"
uv pip install --python "$ENV/bin/python" "torch==2.10.0" "torchvision==0.25.0" --index-url https://download.pytorch.org/whl/cu130
uv pip install --python "$ENV/bin/python" -r "$REPO/configs/perception/requirements-sam3.txt" \
    --extra-index-url https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match
uv pip install --python "$ENV/bin/python" --no-deps -e "$SRC"
"$ENV/bin/python" - <<'EOF'
import torch, sam3
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None)
EOF
echo "SAM 3 env ready at $ENV (weights download on first use: facebook/sam3 rev 3c879f3)"
