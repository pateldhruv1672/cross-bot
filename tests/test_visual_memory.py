import tempfile
import unittest
from pathlib import Path
from cogport.memory import MemoryStore


class VisualMemoryTests(unittest.TestCase):
    def test_visual_provenance_and_vector_search(self):
        with tempfile.TemporaryDirectory() as tmp:
            m = MemoryStore(Path(tmp)/"m.sqlite")
            m.put_entity("cube-1", "block", xyz=(0, 0, 0))
            m.put_entity("cube-2", "block", xyz=(1, 0, 0))
            m.add_visual_observation("o1", "cube-1", "xarm_left", "d435i", "world", (0, 0, 0),
                                     caption="shiny red cube", image_path="frames/1.png")
            self.assertEqual(m.retrieve("shiny red cube")[0]["entity_id"], "cube-1")
            m.attach_embedding("cube-1", "test-encoder", [1., 0., 0.])
            m.attach_embedding("cube-2", "test-encoder", [0., 1., 0.])
            self.assertEqual(m.vector_search("test-encoder", [1., 0., 0.])[0]["entity_id"], "cube-1")
            self.assertEqual(len(m.export()["visual_observations"]), 1)
            m.close()
