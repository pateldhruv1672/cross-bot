"""Find a robot's code-as-policy fallback in a policy registry (kind code_policy, matched by embodiment).

The robot-level subagent entry `<robot>/fallback/code_policy` is canonical. The runtime PR (#58) also lists per-skill
`<robot>/<skill>/code_policy` entries as planned placeholders; they are found only when no robot-level entry exists.
"""
from __future__ import annotations
from typing import Optional, Tuple


def fallback_policy(registry, robot_id: str) -> Tuple[Optional[str], Optional[object]]:
    key = f"{robot_id}/fallback/code_policy"
    impl = registry.policies.get(key)
    if impl is not None and impl.kind == "code_policy" and impl.embodiment == robot_id:
        return key, impl
    for key, impl in registry.policies.items():
        if impl.kind == "code_policy" and impl.embodiment == robot_id:
            return key, impl
    return None, None
