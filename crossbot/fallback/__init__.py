"""Per-robot code-as-policy fallback (issue #52).

When a robot's primary (VLA) skill fails, times out, stops progressing, reports low confidence or is escalated by
RetryGuard, the robot's OWN agent may run this subagent: Qwen writes a short Python program against a robot-specific
whitelisted API (Code as Policies, Liang et al. 2022), the program runs in a restricted interpreter, and every primitive
re-perceives from the robot's own RGB-D sensors, plans against a depth-derived collision world, dry-runs and verifies.

Deployment contract (state/simToReal/sameSystemContract): the same code runs in simulation and on hardware. Inputs are the
robot's measured observations only; simulator object poses, authored layouts, ground-truth odometry and success oracles are
refused here (see perception.py). Commands go only through the robot's ActuatorGate (crossbot/agent/actuation.py).
"""
from .sandbox import SandboxError, BudgetExceeded, validate_program, run_program
from .api import PrimitiveFailed, RobotAPI, primitive
from .agent import CodePolicyFallback, FallbackTrigger, FallbackContext

__all__ = ["SandboxError", "BudgetExceeded", "validate_program", "run_program", "PrimitiveFailed", "RobotAPI", "primitive",
           "CodePolicyFallback", "FallbackTrigger", "FallbackContext"]
