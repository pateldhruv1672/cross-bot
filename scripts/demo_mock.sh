#!/usr/bin/env sh
set -eu
# Install LangGraph first: pip install -e '.[graph-sqlite,test]'
PYTHONPATH=. python - <<'PY'
from langgraph.graph import StateGraph
from langgraph.checkpoint.sqlite import SqliteSaver
print('Using actual LangGraph StateGraph + SQLite checkpoint saver')
PY
PYTHONPATH=. python -m cogport.cli seed-memory --database data/memory.sqlite --snapshot data/seed_snapshot.json
PYTHONPATH=. python -m cogport.cli benchmark --backend mock --checkpoint-db data/graph_checkpoints.sqlite --embodiments xarm_left xarm_right --trials 5 --output results/mock_xarms
PYTHONPATH=. python -m cogport.cli benchmark --backend mock --checkpoint-db data/graph_checkpoints.sqlite --embodiments go2 --planner blind --trials 2 --output results/mock_capability_ablation
PYTHONPATH=. python -m unittest discover -s tests -v
