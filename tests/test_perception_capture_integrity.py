import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "perception"))
import capture_integrity as CI   # noqa: E402


def st(i, v, t, s="train"):
    return {"i": i, "t_wall": t, "perception_validation": {"viewpoint_id": v, "set": s}}


def test_error_times_parse_only_render_memory_errors():
    lines = ["2026-11-12T15:08:02Z [1ms] [Error] [omni.rtx] VkResult: ERROR_OUT_OF_DEVICE_MEMORY",
             "2026-11-12T15:08:03Z [1ms] [Error] [omni.physx] something else",
             "2026-11-12T15:08:04Z [1ms] [Error] [carb] Failed to allocate 848x480 LdrColor resource"]
    ts = CI.error_times(lines)
    assert len(ts) == 2 and ts[1] - ts[0] == 2.0


def test_screen_voids_overlapping_and_incomplete_bursts_only():
    steps = [st(k, "a", 100.0 + k) for k in range(6)] + [st(6 + k, "b", 200.0 + k) for k in range(6)] + \
            [st(12 + k, "c", 300.0 + k, "heldout") for k in range(4)]
    r = CI.screen(steps, [203.0])
    assert r["a"]["valid"] and not r["b"]["valid"] and r["b"]["reasons"] == ["render_gpu_memory_errors_1"]
    assert not r["c"]["valid"] and r["c"]["reasons"] == ["incomplete_burst_4_of_6"]
    assert CI.screen(steps, [107.0])["a"]["valid"] is False          # inside the 2 s pad
    assert CI.screen(steps, [97.0])["a"]["valid"] is False           # whole-second stamp may cover 97.x
    assert CI.screen(steps, [108.0])["a"]["valid"] is True
