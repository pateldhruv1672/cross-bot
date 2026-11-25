import json
import tempfile
import unittest
from pathlib import Path
from cogport.memory import MemoryStore


class MemoryTests(unittest.TestCase):
    def test_semantic_retrieval_snapshot_and_frozen_mode(self):
        with tempfile.TemporaryDirectory() as temp:
            db = Path(temp)/"m.sqlite"
            m = MemoryStore(db)
            m.put_entity("red_ball", "red ball", "world", (1.0, 2.0, 3.0), {"color": "red"})
            m.put_entity("blue_cube", "blue cube", "camera", (1.0, 2.0, 3.0))
            self.assertEqual(m.retrieve("red ball")[0]["entity_id"], "red_ball")
            spatial = m.retrieve("cube", frame="world", xyz=(1., 2., 3.))
            self.assertFalse(any(x["entity_id"] == "blue_cube" for x in spatial))
            snapshot = Path(temp)/"snapshot.json"
            before = m.save_snapshot(snapshot)
            frozen = MemoryStore(db, writable=False)
            with self.assertRaises(PermissionError):
                frozen.put_entity("x", "test")
            self.assertEqual(frozen.fingerprint(), before)
            frozen.close()
            m.close()
            restored = MemoryStore.from_snapshot(snapshot, Path(temp)/"restored.sqlite")
            self.assertEqual(restored.fingerprint(), before)
            restored.close()

    def test_assertion_and_episode(self):
        with tempfile.TemporaryDirectory() as temp:
            m = MemoryStore(Path(temp)/"m.sqlite")
            m.assert_fact("red_ball", "grasp_type", "pinch", "camera")
            m.remember_episode("episode-1", "xarm_left", "T1", True, {"steps": 3})
            data = m.export()
            self.assertEqual(len(data["assertions"]), 1)
            self.assertEqual(len(data["episodes"]), 1)
            m.close()
