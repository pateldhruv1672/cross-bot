import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from cogport.memory import MemoryStore
from cogport.capabilities import CapabilityRegistry
from cogport.types import Task, Skill
from cogport.planner import RulePlanner, BlindPlanner
from cogport.adapters import MockRobot
from cogport.benchmark import run_trial, summarize, retention

ROOT = Path(__file__).resolve().parent.parent
TASK = Task.from_dict(json.loads((ROOT/"configs/tasks/pick_red_ball.json").read_text()))


@unittest.skipUnless(importlib.util.find_spec("langgraph"), "REAL LangGraph package not installed")
class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.memory = MemoryStore(Path(self.temp.name)/"m.sqlite")
        self.memory.put_entity("red_ball", "red ball", "world", (0.4, 0.2, 1.0), observed_at=0)
        self.addCleanup(self.memory.close)
        self.registry = CapabilityRegistry(ROOT/"configs/robots.json")

    def test_frozen_core_and_memory_transfer(self):
        results = []
        for robot in ("xarm_left", "xarm_right"):
            report = run_trial(TASK, robot, self.registry, RulePlanner(), self.memory,
                               MockRobot(robot, TASK), Path(self.temp.name)/"traces.jsonl")
            results.append(report)
        metric = summarize(results)
        self.assertEqual(metric["xarm_left"]["success_rate"], 1.0)
        self.assertEqual(metric["xarm_right"]["success_rate"], 1.0)
        self.assertEqual(len(set(r["memory_hash"] for r in results)), 1)
        self.assertEqual(retention(1, 0.5), 0.5)
        self.assertIsNone(retention(0, 0))

    def test_go2_capability_aware_refusal(self):
        report = run_trial(TASK, "go2", self.registry, RulePlanner(), self.memory,
                           MockRobot("go2", TASK), Path(self.temp.name)/"traces.jsonl")
        self.assertFalse(report["success"])
        self.assertEqual(report["capability_violations"], 0)
        self.assertEqual(report["failure_code"], "CAPABILITY_LIMITATION_REPORTED")

    def test_blind_planner_violation(self):
        report = run_trial(TASK, "go2", self.registry, BlindPlanner(), self.memory,
                           MockRobot("go2", TASK), Path(self.temp.name)/"traces.jsonl")
        self.assertFalse(report["success"])
        self.assertEqual(report["capability_violations"], 1)
        self.assertEqual(report["failure_code"], "UNSUPPORTED_SKILL")

    def test_failure_recovery(self):
        report = run_trial(TASK, "xarm_left", self.registry, RulePlanner(), self.memory,
                           MockRobot("xarm_left", TASK, fail_first_pick=True),
                           Path(self.temp.name)/"traces.jsonl", max_retries=1)
        self.assertTrue(report["success"])
        self.assertEqual(report["recoveries"], 1)

    def test_reject_mixed_memory_or_planner(self):
        a = run_trial(TASK, "xarm_left", self.registry, RulePlanner(), self.memory,
                      MockRobot("xarm_left", TASK), Path(self.temp.name)/"traces.jsonl")
        b = dict(a, memory_hash="other")
        with self.assertRaises(ValueError):
            summarize([a, b])
        c = dict(a, cognitive_hash="other")
        with self.assertRaises(ValueError):
            summarize([a, c])

    def test_unknown_skill_rejected(self):
        with self.assertRaises(ValueError):
            Skill.from_dict({"name": "move_motors"})
