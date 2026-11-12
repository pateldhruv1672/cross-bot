"""Cross-Bot: shared memory and agents for heterogeneous robots (xArm-7, Unitree G1, Unitree Go2).

Components adapted from published work (see docs/MEMORY_AND_AGENTS.md):
  memory.scene_graph / keyframes / analyzer / retriever  <- MessyMem (Banwasi et al., arXiv 2609.15976, CC BY 4.0)
  nav.affordance / nav.planner / nav.grounding            <- MessyNav (Llontop et al., arXiv 2611.07417, CC BY 4.0)
Our extension: properties are scoped as world facts or body-conditioned evidence, so memory written by one
robot can be reused by another through its capability manifest (memory.canvas).
"""
__version__ = "0.1.0"
