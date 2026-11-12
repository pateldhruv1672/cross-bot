# rl_sar policy bridge (simulation only)

Compiles fan-ziqi/rl_sar's core library (pinned `376d42c`) into `rl_sar_bridge <robot>/<config>`, which exchanges
LowState-shaped frames over stdin/stdout. It never talks to a robot. See docs/ROBOT_GO2.md for the frame layout,
parity results and benchmark.

    crossbot/robots/go2/rl_sar_bridge/build.sh          # clone/checkout rl_sar, build against the fvdb env's libtorch
    python crossbot/robots/go2/rl_sar_bridge/parity_check.py   # C++ vs Python re-implementation

rl_sar is Apache-2.0 (Copyright 2024-2025 Ziqi Fan); its sources are compiled from the pinned checkout, not copied here,
except the three Go2 YAMLs in ../rl_sar_configs (unmodified, SPDX header retained).
