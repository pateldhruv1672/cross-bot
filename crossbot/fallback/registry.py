"""Find a robot's code-as-policy fallback in a policy registry (kind code_policy, matched by embodiment)."""
from __future__ import annotations
from typing import Optional, Tuple


def fallback_policy(registry, robot_id: str) -> Tuple[Optional[str], Optional[object]]:
    for key, impl in registry.policies.items():
        if impl.kind == "code_policy" and impl.embodiment == robot_id:
            return key, impl
    return None, None
