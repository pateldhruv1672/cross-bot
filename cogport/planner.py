"""Interchangeable frozen high-level planners (offline fixture and VLM endpoint)."""
import hashlib
import json
import re
from pathlib import Path
from urllib.request import Request, urlopen
from .memory import canonical
from .types import Skill

SYSTEM_PROMPT = """You are a capability-aware robot task planner.
Respond ONLY as JSON: {"skills":[{"name":"locate_object", "object_id":"..."}, ...]}.
Allowed skills: locate_object, inspect_object, pick_object, place_object,
navigate_to, report_limitation. Never output low-level joint commands.
Respect the robot's capability manifest. If a required action is unsupported,
report_limitation instead. Never claim a task was completed without verification.
"""


class RulePlanner:
    """Deterministic reference planner, NOT a VLM and NOT a learned model."""
    model_id = "rule_planner_v1"
    def plan(self, task, capabilities, memories, observation=None):
        if task.goal == "inspect":
            skills = [Skill("locate_object", task.object_id), Skill("inspect_object", task.object_id)]
        elif task.goal == "navigate":
            skills = [Skill("navigate_to", target_id=task.target_id)]
        else:
            skills = [Skill("locate_object", task.object_id), Skill("pick_object", task.object_id),
                      Skill("place_object", task.object_id, task.target_id)]
        for skill in skills:
            if skill.name not in capabilities["skills"]:
                return [Skill("report_limitation", parameters={"unsupported": skill.name,
                            "reason": "Capability unavailable for this embodiment"})]
        return skills


class BlindPlanner(RulePlanner):
    """Controlled capability-ignorant ablation to measure violations."""
    model_id = "blind_rule_planner_v1"
    def plan(self, task, capabilities, memories, observation=None):
        all_capable = {"skills": ["locate_object", "inspect_object", "pick_object", "place_object", "navigate_to"]}
        return super().plan(task, all_capable, memories, observation=observation)


class OpenAICompatibleVLM:
    """Calls a separately hosted multimodal OpenAI-compatible API (e.g. Gemma).

    The exact image payload must be supplied externally; this adapter does not
    claim to perform real RGB-D perception by itself.
    """
    def __init__(self, endpoint, model, api_key="", timeout=90):
        self.endpoint, self.model_id, self.api_key, self.timeout = endpoint, model, api_key, timeout

    def plan(self, task, capabilities, memories, observation=None):
        content = {"task": task.to_dict(), "capabilities": capabilities, "memory": memories}
        if observation:
            # Explicitly tag privileged state so trials can distinguish from visual reasoning.
            content["observation_metadata"] = {k: v for k, v in observation.items()
                                               if k not in ("images_png_base64", "joint_positions")}
        user_content = [{"type": "text", "text": canonical(content)}]
        for camera_key, png_b64 in (observation or {}).get("images_png_base64", {}).items():
            user_content.append({"type": "text", "text": f"Camera observation: {camera_key}"})
            user_content.append({"type": "image_url", "image_url":
                                 {"url": "data:image/png;base64," + png_b64}})
        body = {"model": self.model_id, "temperature": 0, "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content}]}
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = Request(self.endpoint, data=canonical(body).encode(), headers=headers)
        with urlopen(request, timeout=self.timeout) as response:
            data = json.load(response)
        raw = data["choices"][0]["message"]["content"].strip()
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw)
        parsed = json.loads(raw)
        if not isinstance(parsed.get("skills"), list) or len(parsed["skills"]) > 20:
            raise ValueError("Invalid VLM skill list")
        return [Skill.from_dict(s) for s in parsed["skills"]]


def cognitive_fingerprint(planner):
    # Detect edited planner code and common skill definitions, not just renamed models.
    from .types import SKILLS
    code_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    schema_sha = hashlib.sha256((Path(__file__).parent / "types.py").read_bytes()).hexdigest()
    graph_sha = hashlib.sha256((Path(__file__).parent / "langgraph_agent.py").read_bytes()).hexdigest()
    return hashlib.sha256(canonical({"model_id": planner.model_id, "prompt": SYSTEM_PROMPT,
                                   "skill_schema": sorted(SKILLS), "planner_code_sha": code_sha,
                                   "skill_schema_code_sha": schema_sha, "langgraph_code_sha": graph_sha}).encode()).hexdigest()
