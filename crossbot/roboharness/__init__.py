"""RoboHarness baseline (Huang et al., arXiv 2607.18060v3): memory-driven orchestration of heterogeneous robot policies.

Faithful re-implementation used as the main baseline of the Cross-Bot thesis. Paper equations and hyperparameters are
collected in docs/roboharness/PAPER_SPEC.md; every deviation is listed in docs/roboharness/DEVIATIONS.md.

Layout
  cards.py          policy cards (data files under configs/roboharness/cards)
  state.py          raw robot state s~ = [p, q, theta] and the per-bank min-max normalisation (App. C.2)
  kinematics.py     numpy forward kinematics for the xArm-7 station (end-effector part of s~)
  memory.py         policy-specific episodic banks M_i (linked nodes), hierarchical retrieval, execution log H
  encoders.py       frozen SigLIP2 + DINOv2 visual and BGE text encoders (App. C.1)
  ranksvm.py        linear pairwise ranking SVM progress estimator f_score (App. C.2)
  bridge.py         Memory Bridge (Sec. 4.2.2): local progress, support region, threshold schedule, motion cost
  understanding.py  the five understanding skills (Sec. 4.1, App. C.1)
  agent.py          orchestration agent (open-model LLM backend) and its structured prompts
  routing_code.py   evolvable routing code (harness refinement target), sandboxed load and validation
  evolution.py      policy adaptation, harness refinement, metadata update; directional grid tuner (App. C.3)
  policies.py       heterogeneous policies wrapped as skills (ACT server, scripted expert, openpi pi0.5, OG primitives)
  motion.py         motion planners for bridge trajectories (cuRobo service, OmniGibson cuRobo, linear fallback)
  orchestrator.py   the RoboHarness execution loop
  envs/             environment adapters behind one interface (coffee_lab Isaac, BEHAVIOR/OmniGibson, recorded replay)
  train.py          offline entrypoints: build memory banks, calibrate/validate bridge, evolution phase
  run_eval.py       evaluation entrypoint (one YAML experiment config)
"""
__all__ = ["__version__"]
__version__ = "0.1.0"
