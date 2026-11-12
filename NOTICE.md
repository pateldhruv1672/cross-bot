# Third-party code and assets

- `assets/ufactory/`: UFactory xArm-7 and xArm gripper USD and URDF, taken from the NVIDIA Isaac Sim asset library (UFactory robot description). Their original licenses apply; do not redistribute publicly without checking them.
- `integrations/cloak/patches/`: changes on top of Cloak (https://github.com/Stanford-TML/cloak, MIT License, Copyright (c) 2026 Michael Piseno, Guy Tevet and C. Karen Liu, Stanford University). The patches include xArm-7 meshes from MuJoCo Menagerie (`ufactory_xarm7`), whose own license applies.
- `openpi_client` is copied at setup time from the Cloak/openpi repository, not stored here.
- `crossbot/memory/analyzer.py`, `crossbot/memory/retriever.py`, `crossbot/agent/planner.py`: prompts adapted from MessyMem (Banwasi et al., arXiv 2609.15976, CC BY 4.0).
- `crossbot/nav/`: prompts adapted from MessyNav (Llontop et al., arXiv 2611.07417, CC BY 4.0).
- AgentCanvas (Apache-2.0, github.com/jianzhou0420/AgentCanvas, commit 086e119) is a dependency, not vendored.
- Neo4j 5.26 Community Edition (GPLv3; server run as an unmodified Docker image `neo4j:5.26.33-community`, used for research) is the memory store; the Python driver `neo4j` and `neo4j-graphrag` are Apache-2.0 dependencies, not vendored.
