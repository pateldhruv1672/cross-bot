# Memory, retrieval and agents

How Cross-Bot's robots remember, retrieve and act, which published work each part comes from, and how retrieval is
benchmarked. Code: `crossbot/`. Tests: `tests/test_crossbot.py`. Benchmark: `crossbot/bench/`, configs in `configs/bench/`.

## Architecture

```mermaid
flowchart TB
  subgraph R1["each robot (G1, bimanual xArm-7, Go2): same agent code"]
    LG["LangGraph agent<br/>observe -> retrieve -> plan -> act -> analyze -> remember"]
    LM[("local memory graph")]
    AC["AgentCanvas body graph<br/>request -> robot bridge -> perceive"]
    LG <--> LM
    LG -- "act / observe" --> AC
  end
  AC --> ROB["robot or Isaac twin<br/>(symbolic backend in tests)"]
  LM -- "push (world facts + body evidence)" --> CV[("shared canvas<br/>temporal memory graph + task ledger")]
  CV -- "GraphRAG retrieval<br/>capability-filtered view" --> LG
```

| Layer | What | Where |
|---|---|---|
| Agent loop | LangGraph `StateGraph`, identical for all robots; optional SQLite checkpointing to resume a run | `crossbot/agent/graph.py` |
| Body | One AgentCanvas graph per robot system; only the bridge node differs (`graph_diff` = adaptation cost) | `crossbot/bodies/agentcanvas_body.py` |
| Memory store | Temporal property graph: facts with validity intervals, provenance, world vs body scope; append-only SQLite log | `crossbot/memory/graph.py` |
| Shared memory | Shared canvas: merge of all robots' facts, `locked` promotion rule, cross-body transfer verdicts, task ledger | `crossbot/memory/canvas.py` |
| Retrieval | GraphRAG (entity linking + time-aware graph walk + relation awareness); baselines BM25, dense, hybrid, temporal | `crossbot/retrieval/` |
| Visual evidence | MessyMem two-stage keyframe selection over the retrieved facts' evidence | `crossbot/memory/retriever.py`, `keyframes.py` |
| Learning from doing | MessyMem interaction analyzer (failed grasp vs locked, contents, outcomes) | `crossbot/memory/analyzer.py` |
| Interactive navigation | MessyNav affordance reasoner (can / should move), planner, VLM pointing + depth grounding | `crossbot/nav/` |
| Capabilities | Per-robot manifests written into prompts and used for transfer verdicts | `crossbot/robots/manifests.py` |

Diagram sources (Mermaid): `docs/diagrams/implementation_status.mmd` (done vs pending), `model.mmd` (one robot, components by paper), `paper_strategies.mmd` (paper -> strategy -> experiment E-Mem, E1-E9). The same diagrams are in the Google Doc review (2026-11-11 section).

## Where each idea comes from, and what we changed

| Source | Taken | Changed for several robots |
|---|---|---|
| **MessyMem** (Banwasi et al., arXiv 2609.15976, CC BY 4.0) | node/property format, interaction analyzer prompt and schema (task_success, failure_reason, property_updates, contents_updates), keyframe triggers and metadata, two-stage retrieval prompts, closed-loop planner (execute first step, replan) | facts keep **history** (validity intervals) instead of overwriting; every fact has an **observer robot**; body-dependent properties (pickable, pushable, accessible, failed open) are **body-conditioned evidence**, never world facts; `locked` becomes a world fact only by a promotion rule (force above the door's opening force, or two different bodies failed with contact); identities are kept across tasks |
| **MessyNav** (Llontop et al., arXiv 2611.07417, CC BY 4.0) | two-question affordance prompt (can / should), "objects that function together", interactive-navigation planner, pointing prompt, depth deprojection | robot limits come from each robot's **manifest**; a robot without an arm (Go2) can never be labelled able to move objects (enforced in code, not only in the prompt) and gets `request_help`; affordance labels are stored as that robot's body-conditioned facts |
| **AgentCanvas** (Zhou et al., arXiv 2606.30111, Apache-2.0, commit 086e119) | typed node graph, the robot/simulator as a node, graph JSON as the artifact | one body graph per robot system; the reasoning graph (LangGraph) is held fixed, so the body-graph diff is a concrete adaptation cost |
| **LangGraph** | `StateGraph`, conditional routing, checkpointers | the per-robot agent loop |
| **GraphRAG** (idea) | retrieve by linking the query to graph entities and expanding along relations | robot memory is already a graph, so retrieval walks it directly (no document chunking or community summaries) and is time-aware |

## What go2_ros (branches teach_repair, exploer_plus) had and lacked

It had a real world-memory layer (rooms, objects, facts in JSONL plus a Kuzu graph, confidence-based promotion, name
de-duplication), periodic VLM checkpoints, frontier and object explorers, Nav2 integration and LangGraph supervisors.
It lacked the mechanisms that make MessyMem and MessyNav work: no interaction analyzer (failed actions never updated
memory), no keyframes or two-stage visual retrieval, no affordance stage, and promotion by confidence alone (a
body-dependent result could become a permanent world fact). Its Go2 Nav2 / frontier-exploration stack is a candidate
**Go2 bridge backend** for the body graph; its memory is replaced by the temporal graph here.

## Retrieval benchmark

**Data.** `crossbot/bench/labworld.py` simulates the lab minute by minute: people arrive, sit, move and leave;
objects move between surfaces and cabinets; doors open and close; G1 finds a locked door through a failed pull;
the xArm brews coffee and puts the cup on the tray; G1 carries the tray to a guest; G1 inspects cabinets. Each robot
records only what it observes and each change is observed with probability 0.9, so memory can be stale. Queries
are generated from the **memory** with gold fact ids: current location, location at a clock time, previous location,
which room (multi-hop), people, doors, cabinet contents, capability evidence, event order.

**Held-out protocol.** Retriever development used world seeds 0-2 and template wording. Reported numbers use seeds
10-12 (never inspected during development), scored on the template wording AND on a frozen set of paraphrases
written by an independent LLM (`data/bench/paraphrases_heldout.json`, gpt-5-mini, prompt stored in the file).

**Metrics.** hit@k (any correct evidence in the top k), recall@k (all required facts, e.g. every link of a multi-hop
chain), MRR, nDCG@10, **stale_above_gold** (a superseded version of the same fact outranks the correct one: the
temporal-consistency error), latency, context tokens. Outputs per run: config, environment (git revision, versions,
host), per-query JSONL, summary CSV and Markdown.

```bash
.venv_crossbot/bin/python -m crossbot.bench.run --config configs/bench/heldout.yaml --out results/bench
.venv_crossbot/bin/python -m crossbot.bench.paraphrase --config configs/bench/heldout.yaml --out data/bench/new.json   # new held-out wording
```

### Result (2026-11-11, DGX Spark, git fd89a21, seeds 10-12, 324 questions x 2 wordings)

| retriever | wording | hit@1 | recall@10 | MRR | stale above gold |
|---|---|---|---|---|---|
| BM25 | template / paraphrase | 0.441 / 0.426 | 0.740 / 0.734 | 0.630 / 0.620 | 0.421 / 0.425 |
| dense (bge-small) | template / paraphrase | 0.506 / 0.528 | 0.799 / 0.799 | 0.683 / 0.693 | 0.432 / 0.397 |
| hybrid (RRF) | template / paraphrase | 0.494 / 0.472 | 0.785 / 0.776 | 0.679 / 0.662 | 0.428 / 0.425 |
| hybrid + temporal rerank | template / paraphrase | 0.858 / 0.781 | 0.884 / 0.836 | 0.898 / 0.824 | 0.000 / 0.056 |
| GraphRAG without time | template / paraphrase | 0.525 / 0.525 | 0.981 / 0.979 | 0.728 / 0.730 | 0.481 / 0.470 |
| **GraphRAG (time-aware)** | template / paraphrase | **0.957 / 0.901** | **0.994 / 0.957** | **0.975 / 0.925** | **0.000 / 0.056** |

Reading: without time handling every method returns stale versions about 40-50% of the time; graph structure alone
lifts recall (multi-hop chains, events) but not the top answer; time-aware reranking fixes staleness; GraphRAG with
time is best on every question type. Full per-type table: `docs/results/bench_heldout_2026-11-11.md`.

**Limits (read before citing).**
- Synthetic, templated world written by the same author as the retrievers; GraphRAG uses the same graph schema the
  generator writes. Real perception noise (wrong labels, duplicate tracks, missed associations) is absent.
- Small memories (about 400 facts per world). `configs/bench/scale.yaml` runs longer deployments; not yet reported.
- Time intent is parsed by rules: paraphrases such as "prior to its last move" are missed (previous-location hit@1
  0.70 on paraphrases). Not patched against the held-out set; replace with a learned/LLM intent classifier and
  re-test on a NEW held-out set.
- Door and event-order questions are still weak for every method (n = 9 and 24).
- No end-to-end answer accuracy yet (retrieval only); a reader stage is the next metric.
- Reproducibility: GraphRAG and temporal results are identical across x86 (sandbox) and aarch64 (Spark); BM25/dense
  differ by up to about 1 point (float summation order, ONNX on different CPUs). Run with PYTHONHASHSEED=0 for
  identical tie-breaking on one machine.
