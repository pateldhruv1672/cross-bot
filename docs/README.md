# Documentation index

## Start here

| Document | What |
|---|---|
| [../README.md](../README.md) | Project overview, status, repository map, running |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Agent teams, decision cycle, memory and EventLog, perception, machines (current) |
| [thesis/RESEARCH_QUESTIONS.md](thesis/RESEARCH_QUESTIONS.md) | Research questions, metrics and benchmark suite (current) |
| [SETUP.md](SETUP.md) | Machines, services, ports and launchers |
| [INTEGRATION_BRANCH.md](INTEGRATION_BRANCH.md) | Branch policy: `main` holds the consolidated thesis code |
| [../crossbot/agents/team/CONTRACT.md](../crossbot/agents/team/CONTRACT.md) | Team runtime API that every robot team builds on |
| [../crossbot/agents/team/LIVE_CAFE.md](../crossbot/agents/team/LIVE_CAFE.md) | Integrated live café run: host, bindings and readiness checks |

## Topic guides

Written during development; each states its date at the top. Where a guide and ARCHITECTURE.md disagree, ARCHITECTURE.md describes the current system.

- Agents and safety: [AGENT_SAFETY.md](AGENT_SAFETY.md), [FALLBACK.md](FALLBACK.md), [MEMORY_AND_AGENTS.md](MEMORY_AND_AGENTS.md)
- Robots: [ROBOT_G1.md](ROBOT_G1.md), [ROBOT_G1_TRAY.md](ROBOT_G1_TRAY.md), [G1_CUROBO_ARMS.md](G1_CUROBO_ARMS.md), [ROBOT_GO2.md](ROBOT_GO2.md), [ROBOT_ONBOARDING.md](ROBOT_ONBOARDING.md)
- Perception and models: [PERCEPTION.md](PERCEPTION.md), [COSMOS_SERVING.md](COSMOS_SERVING.md), [LLM_SERVING.md](LLM_SERVING.md), [SENSORS.md](SENSORS.md), [NAVIGATION.md](NAVIGATION.md)
- Environments: [COFFEE_LAB.md](COFFEE_LAB.md), [ENV_PACKS.md](ENV_PACKS.md)
- Data and training: [DATASETS.md](DATASETS.md), [DATA_AND_TRAINING.md](DATA_AND_TRAINING.md), [datasets/](datasets/) (dataset cards, attribution, storage), [thesis/report_metrics/](thesis/report_metrics/README.md), [thesis/policy_evaluation/](thesis/policy_evaluation/README.md) (paired A/B tests and training-vs-rollout drift of the trained xArm policies)
- Sim-to-real: [SIM_TO_REAL.md](SIM_TO_REAL.md)

## Historical records

Kept for traceability; they describe earlier plans and experiments and are not updated.

- [history/](history/): previous versions of ARCHITECTURE.md and RESEARCH_QUESTIONS.md
- [strategies/](strategies/), [results/](results/), [evidence/](evidence/): preregistrations and results of the November 2026 planning and memory experiments
- [eval/](eval/), [pi05/](pi05/), [roboharness/](roboharness/), [datagen/](datagen/), [experiments/](experiments/), [assets/](assets/): protocols, screens and asset studies
- [integration/](integration/): branch and merge logs from before the consolidation
- [VERIFICATION.md](VERIFICATION.md), [PILOT_INTEGRATION.md](PILOT_INTEGRATION.md), [DATASETS_SURVEY.md](DATASETS_SURVEY.md), [diagrams/](diagrams/)
