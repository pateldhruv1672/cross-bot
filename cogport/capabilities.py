"""Manifest-driven skill validation. Embodiments may change; cognitive code may not."""
import json
from pathlib import Path
from .types import Skill


class CapabilityRegistry:
    def __init__(self, manifest_path):
        self.manifests = json.loads(Path(manifest_path).read_text(encoding="utf-8"))["embodiments"]

    def manifest(self, embodiment):
        if embodiment not in self.manifests:
            raise KeyError(f"Unknown embodiment {embodiment}")
        return self.manifests[embodiment]

    def validate(self, embodiment, skill: Skill):
        conf = self.manifest(embodiment)
        if skill.name == "report_limitation":
            return True, "OK"
        if skill.name not in conf["skills"]:
            return False, "UNSUPPORTED_SKILL"
        if not conf.get("ready", True):
            return False, "EMBODIMENT_NOT_READY"
        return True, "OK"
