# Actual LangGraph integration

Orchestration is implemented with the **real** `langgraph.graph.StateGraph`,
not a custom imitation. `cogport/langgraph_agent.py` defines `AgentState` as a
`TypedDict` and compiles a graph with these nodes:

```mermaid
flowchart TD
  START --> observe --> retrieve_memory --> plan
  plan --> select{more skills?}
  select -->|yes| validate
  select -->|no| verify
  validate -->|allowed| execute
  validate -->|blocked| finalize
  execute --> outcome{skill success?}
  outcome -->|yes| advance --> select
  outcome -->|retry allowed| recover --> execute
  outcome -->|retries exhausted| finalize
  verify --> finalize --> END
```

Graph state stores: task, capability manifest, observation (including camera
frames), retrieved immutable memories, skill plan, selected skill index, number
of attempts/recoveries, verification, error status and latency.

## Install and run

```bash
python -m pip install -e '.[graph-sqlite,test,workers]'
python -m cogport.cli seed-memory \
  --database data/memory.sqlite --snapshot data/seed_snapshot.json
cogport benchmark --backend mock --planner rule \
  --checkpoint-db data/graph_checkpoints.sqlite \
  --embodiments xarm_left xarm_right --trials 3 \
  --output results/mock_langgraph
python -m unittest discover -s tests -v
```

`SqliteSaver.from_conn_string` persists LangGraph thread checkpoints. Each
trial has a unique `thread_id` and a separate immutable semantic-memory
fingerprint. LangGraph checkpoint state is **short-term execution state**;
`cogport/memory.py` is the **long-term semantic/episodic spatial memory**.
They are not interchangeable. `LANGGRAPH_STRICT_MSGPACK=true` is recommended
for DB checkpoint deserialization security.

The VLM planner remains externally hosted and is never replaced by a rule
planner in a real VLM condition. The `rule` planner is explicitly labelled
as an offline reference/ablation; it still runs inside real LangGraph.

## Runtime verification

The `tests/test_benchmark.py` suite checks graph execution, capability refusal,
retry routing and cognitive/memory invariants using the real LangGraph runtime.
If LangGraph is absent, those tests SKIP: passing static tests must not be
presented as runtime proof. The offline environment in which this ZIP was
created had no PyPI connectivity and could not install LangGraph.
