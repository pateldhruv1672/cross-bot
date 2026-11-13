import math
import numpy as np
from crossbot.datagen import world as W


def _rot(q, v):
    w, x, y, z = q
    R = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
    return R @ np.asarray(v, float)


def test_front_face_press_is_horizontal_along_minus_normal():
    feats = {"buttons": {"one_cup": [-0.58, -0.02, 1.15]}, "button_normal": [1.0, 0.0, 0.0]}
    quats, pre, push = W.press_poses(feats, 0.0, "one_cup")
    assert np.allclose(pre, [-0.52, -0.02, 1.15]) and np.allclose(push, [-0.5845, -0.02, 1.15])
    z = _rot(quats[0], [0, 0, 1]); x = _rot(quats[0], [1, 0, 0]); y = _rot(quats[0], [0, 1, 0])
    assert np.allclose(z, [-1, 0, 0], atol=1e-9)            # tool points into the face
    assert x[2] > 0.99                                        # tool +x up: wrist camera above the gripper
    assert abs(y[2]) < 1e-9 and abs(y[1]) > 0.99              # finger closing axis along the button row


def test_legacy_top_buttons_press_down():
    feats = {"buttons": {"power": [0.0, 0.0, 1.2]}}
    quats, pre, push = W.press_poses(feats, 0.0, "power")
    assert np.allclose(pre, [0, 0, 1.26]) and np.allclose(push, [0, 0, 1.1955])
    assert np.allclose(_rot(quats[0], [0, 0, 1]), [0, 0, -1], atol=1e-9)
