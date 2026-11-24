import numpy as np
from crossbot.roboharness.encoders import FakeEncoders
from crossbot.roboharness.memory import EpisodicBank, ExecutionLog, Node
from crossbot.roboharness.state import MinMaxNormalizer, canonical_quat
from rh_fakes import make_bank


def test_retrieval_text_then_visual_with_ties():
    enc = FakeEncoders(16)
    b = make_bank("p", ["reach", "press the button"], enc, n_traj=2, length=10)
    ids, sc = b.retrieve(enc.text(["reach"])[0], enc.image([np.full((8, 8, 3), 30, np.uint8)]), k_text=3, k_vis=4, alpha=0.5)
    assert len(ids) == 4
    assert all(b.subtasks[b.sub_of[i]] == "reach" for i in ids)     # ties kept: every node of the tied subtask is eligible
    assert np.all(np.diff(sc["vis"]) <= 1e-9)                         # best first


def test_expand_respects_subtask_and_gripper():
    enc = FakeEncoders(8)
    b = EpisodicBank("p", 9, 1, {"siglip": 8, "dino": 8}, 8)
    e = enc.image([np.zeros((4, 4, 3), np.uint8)]); g1, g2 = enc.text(["a"])[0], enc.text(["b"])[0]
    nodes = [Node("a", np.full(9, k), np.array([0.0 if k < 4 else 1.0]), e, {}, g1) for k in range(6)]
    nodes += [Node("b", np.full(9, 6 + k), np.array([1.0]), e, {}, g2) for k in range(3)]
    b.add_trajectory(nodes)
    seg = b.expand(2, radius=10)
    assert seg.node_ids.tolist() == [0, 1, 2, 3]                    # stops at gripper change
    assert seg.offsets.tolist() == [-2, -1, 0, 1]
    seg = b.expand(5, radius=10)
    assert seg.node_ids.tolist() == [4, 5]                          # stops at subtask change


def test_save_load_roundtrip(tmp_path):
    enc = FakeEncoders(8)
    b = make_bank("p", ["reach"], enc, n_traj=2, length=5)
    b.save(tmp_path / "bank"); c = EpisodicBank.load(tmp_path / "bank")
    assert len(c) == len(b) and c.subtasks == b.subtasks and np.allclose(c.S_raw, b.S_raw)
    assert c.trajs[1]["start"] == 5


def test_normalizer_matches_paper_formula():
    S = np.array([[0.0, 1.0, 5.0], [2.0, 1.0, 7.0]])
    n = MinMaxNormalizer.fit(S, eps=1e-3)
    out = n(np.array([[1.0, 1.0, 9.0]]))
    assert np.allclose(out, [[0.5, 0.0, 2.0]])                     # constant dim divided by eps; outside range > 1
    assert np.allclose(canonical_quat([-1, 0, 0, 0]), [1, 0, 0, 0])


def test_execution_log_persists(tmp_path):
    L = ExecutionLog(tmp_path / "h.jsonl"); L.append("stage_result", subtask="a", ok=False, arr=np.arange(3))
    L2 = ExecutionLog(tmp_path / "h.jsonl")
    assert L2.query(kinds=["stage_result"])[0]["arr"] == [0, 1, 2]
