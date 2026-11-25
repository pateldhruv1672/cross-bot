"""Robots implement skills; the cognitive core never imports an Isaac SDK."""
import json
import time
from dataclasses import dataclass
from urllib.request import Request, urlopen
from .types import SkillResult


class MockRobot:
    """Stateful deterministic test double. Success here is NOT simulation evidence."""
    def __init__(self, name, task, fail_first_pick=False):
        self.name, self.task, self.fail_first_pick = name, task, fail_first_pick
        self.reset()

    def reset(self):
        self.held = None
        self.location = {self.task.object_id: "table"}
        self.pick_attempts = 0

    def observe(self):
        return {"source": "mock_ground_truth", "objects": {key: {"location": val}
                for key, val in self.location.items()}, "images_png_base64": {}}

    def execute(self, skill):
        if skill.name == "report_limitation":
            return SkillResult(False, "CAPABILITY_LIMITATION_REPORTED", skill.parameters)
        if skill.name == "locate_object":
            return SkillResult(skill.object_id in self.location, "LOCATED" if skill.object_id in self.location else "NOT_FOUND",
                               {"object_id": skill.object_id, "location": self.location.get(skill.object_id)})
        if skill.name == "inspect_object":
            return SkillResult(skill.object_id in self.location, "INSPECTED", {"object_id": skill.object_id})
        if skill.name == "navigate_to":
            return SkillResult(True, "NAVIGATED", {"target_id": skill.target_id})
        if skill.name == "pick_object":
            self.pick_attempts += 1
            if self.fail_first_pick and self.pick_attempts == 1:
                return SkillResult(False, "GRASP_SLIPPED")
            if self.location.get(skill.object_id) != "table":
                return SkillResult(False, "OBJECT_NOT_AVAILABLE")
            self.held = skill.object_id
            self.location[skill.object_id] = "in_gripper"
            return SkillResult(True, "GRASP_VERIFIED", {"held": self.held})
        if skill.name == "place_object":
            if self.held != skill.object_id:
                return SkillResult(False, "NOT_HOLDING_OBJECT")
            self.location[skill.object_id] = skill.target_id
            self.held = None
            return SkillResult(True, "PLACEMENT_VERIFIED", {"target_id": skill.target_id})
        raise ValueError(skill.name)

    def verify(self, task):
        if task.goal == "pick_place":
            return self.location.get(task.object_id) == task.target_id and self.held is None
        return True


class RemoteIsaacRobot:
    """Bridge API client. There is no fake success fallback.

    Despite the name, nothing here is Isaac-specific: this class only speaks
    plain HTTP/JSON against /observe, /command, /reset, /health. Any process
    that implements that same contract -- isaacsim/run_scene.py for
    simulation, workers/real_xarm_bridge.py for real xArm7 hardware -- works
    behind this adapter with zero changes to cognitive core. See
    docs/SIM2REAL.md for the full contract and the sim/real parity invariant
    (identical joint-map safety gating on both sides).
    """
    def __init__(self, name, task, base_url="http://127.0.0.1:8765", policy_url=None, max_actions=50,
                 expected_policy=None, expected_kind=None):
        self.name, self.task, self.base_url, self.policy_url = name, task, base_url.rstrip('/'), policy_url
        self.max_actions = max_actions
        self.expected_policy = expected_policy
        self.expected_kind = expected_kind
        self._checked_policy = False

    def _request(self, route, payload=None, base=None):
        url = (base or self.base_url).rstrip('/') + route
        body = None if payload is None else json.dumps(payload).encode()
        req = Request(url, data=body, headers={"Content-Type": "application/json"},
                      method="POST" if payload is not None else "GET")
        with urlopen(req, timeout=120) as result:
            return json.load(result)

    def reset(self):
        self._checked_policy = False
        if self.policy_url:
            health = self._request("/health", base=self.policy_url)
            if not health.get("healthy") or not health.get("mapping_approved"):
                raise RuntimeError("VLA policy service is unhealthy or mapping not approved")
            if self.expected_kind and health.get("kind") != self.expected_kind:
                raise RuntimeError(f"Policy backend mismatch: expected {self.expected_kind}, got {health.get('kind')}")
            if self.expected_policy and health.get("model") != self.expected_policy:
                raise RuntimeError(f"Policy checkpoint mismatch: expected {self.expected_policy}, got {health.get('model')}")
            self._checked_policy = True
        response = self._request("/reset", {"robot": self.name})
        if not response.get("ok"):
            raise RuntimeError(f"Isaac reset failed: {response}")

    def observe(self):
        return self._request("/observe?robot=" + self.name)

    def execute(self, skill):
        started = time.monotonic()
        if skill.name == "report_limitation":
            return SkillResult(False, "CAPABILITY_LIMITATION_REPORTED", skill.parameters)
        if skill.name in ("locate_object", "inspect_object"):
            response = self._request("/observe?robot=" + self.name)
            # Observations need a separately configured perceptual verifier.
            ok = bool(response.get("objects", {}).get(skill.object_id))
            return SkillResult(ok, "LOCATED" if ok else "NOT_OBSERVED", response, time.monotonic()-started)
        if skill.name == "navigate_to":
            return SkillResult(False, "NAVIGATION_CONTROLLER_NOT_CONFIGURED")
        if skill.name in ("pick_object", "place_object"):
            if not self.policy_url:
                return SkillResult(False, "VLA_POLICY_ENDPOINT_NOT_CONFIGURED")
            for index in range(self.max_actions):
                obs = self._request("/observe?robot=" + self.name)
                prediction = self._request("/predict", {"robot": self.name,
                      "instruction": self.task.instruction, "observation": obs}, base=self.policy_url)
                commands = prediction.get("joint_targets", {})
                if not isinstance(commands, dict) or not commands:
                    return SkillResult(False, "VLA_ACTION_MAPPING_MISSING", prediction)
                command_response = self._request("/command", {"robot": self.name, "targets": commands})
                if not command_response.get("ok"):
                    return SkillResult(False, "SIM_COMMAND_REJECTED", command_response)
                # No inferred success: only verified target/attachment observations may finish the skill.
                new_obs = self._request("/observe?robot=" + self.name)
                verified = new_obs.get("verified", {})
                if verified.get(skill.name) is True:
                    return SkillResult(True, "SIM_VERIFIED", new_obs, time.monotonic()-started)
            return SkillResult(False, "SKILL_TIMEOUT_UNVERIFIED", {"steps": self.max_actions}, time.monotonic()-started)
        return SkillResult(False, "UNIMPLEMENTED_SKILL")

    def verify(self, task):
        obs = self._request("/observe?robot=" + self.name)
        return obs.get("verified", {}).get("task_complete") is True
