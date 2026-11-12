#!/bin/bash
# Separate venv for LeRobot export/QA/training on the DGX Spark (aarch64, CUDA 13). Not part of requirements-crossbot.txt.
set -e
ENV=${1:-$HOME/Dhruv/envs/lerobot}
[ -d "$ENV" ] || uv venv --python 3.12 "$ENV"
source "$ENV/bin/activate"
uv pip install "lerobot[dataset,smolvla,pi,peft]==0.7.0" pytest \
  --extra-index-url https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match
env -u PYTHONPATH python -c "import lerobot, torch; from lerobot.datasets.lerobot_dataset import CODEBASE_VERSION as V; print(lerobot.__version__, torch.__version__, torch.cuda.is_available(), V)"
