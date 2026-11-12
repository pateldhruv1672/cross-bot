"""Camera calibration for the real bench, written so the twin can use the same numbers (real-to-sim).

* Wrist cameras (eye-in-hand): a ChArUco board lies fixed on the table; the arm visits 15-25 poses with varied
  rotations; T_tcp_cam = hand-eye solve (OpenCV calibrateHandEye) from (T_base_tcp, T_cam_board) pairs.
* Bird's-eye camera (eye-to-hand): the board is held by a gripper; the same solve on inverted arm poses gives
  T_base_cam for that arm, and T_world_cam once T_world_base is known.
* Residuals: with the solved transform, the board must map to ONE pose (fixed-board case) or ONE pose in the
  gripper (held-board case) across all samples; their spread is the calibration error we report and later use
  as the camera-pose randomization range in simulation.
"""
from __future__ import annotations
from typing import Dict, List, Optional, Tuple
import numpy as np
import cv2

METHODS = {"tsai": cv2.CALIB_HAND_EYE_TSAI, "park": cv2.CALIB_HAND_EYE_PARK, "horaud": cv2.CALIB_HAND_EYE_HORAUD,
           "andreff": cv2.CALIB_HAND_EYE_ANDREFF, "daniilidis": cv2.CALIB_HAND_EYE_DANIILIDIS}


def make_board(squares=(7, 5), square_m=0.04, marker_m=0.03, dictionary=cv2.aruco.DICT_5X5_100):
    d = cv2.aruco.getPredefinedDictionary(dictionary)
    return cv2.aruco.CharucoBoard(squares, square_m, marker_m, d)


def detect_board_pose(image: np.ndarray, K: np.ndarray, dist: Optional[np.ndarray], board, min_corners: int = 8):
    """Returns dict(ok, T_cam_board, corners, reproj_px). image RGB or grey."""
    grey = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    det = cv2.aruco.CharucoDetector(board)
    cc, ci, _, _ = det.detectBoard(grey)
    if ci is None or len(ci) < min_corners:
        return {"ok": False, "corners": 0 if ci is None else int(len(ci))}
    obj, img = board.matchImagePoints(cc, ci)
    dist = np.zeros(5) if dist is None else dist
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return {"ok": False, "corners": int(len(ci))}
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
    err = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img.reshape(-1, 2)) ** 2, axis=1))))
    T = np.eye(4); T[:3, :3] = cv2.Rodrigues(rvec)[0]; T[:3, 3] = tvec.ravel()
    return {"ok": True, "T_cam_board": T, "corners": int(len(ci)), "reproj_px": err}


def _split(Ts):
    return [T[:3, :3] for T in Ts], [T[:3, 3].reshape(3, 1) for T in Ts]


def _spread(Ts: List[np.ndarray]) -> Dict[str, float]:
    P = np.array([T[:3, 3] for T in Ts]); R0 = Ts[0][:3, :3]
    ang = [np.degrees(np.arccos(np.clip((np.trace(R0.T @ T[:3, :3]) - 1) / 2, -1, 1))) for T in Ts]
    return {"trans_std_mm": float(np.linalg.norm(P.std(axis=0)) * 1000), "trans_max_dev_mm": float(np.max(np.linalg.norm(P - P.mean(0), axis=1)) * 1000),
            "rot_max_dev_deg": float(np.max(ang))}


def solve_eye_in_hand(T_base_tcp: List[np.ndarray], T_cam_board: List[np.ndarray], method: str = "park") -> Tuple[np.ndarray, Dict[str, float]]:
    """Wrist camera. Returns T_tcp_cam and the spread of the implied (fixed) board pose in the base frame."""
    Rg, tg = _split(T_base_tcp); Rt, tt = _split(T_cam_board)
    R, t = cv2.calibrateHandEye(Rg, tg, Rt, tt, method=METHODS[method])
    X = np.eye(4); X[:3, :3] = R; X[:3, 3] = t.ravel()
    return X, _spread([A @ X @ B for A, B in zip(T_base_tcp, T_cam_board)])


def solve_eye_to_hand(T_base_tcp: List[np.ndarray], T_cam_board: List[np.ndarray], method: str = "park") -> Tuple[np.ndarray, Dict[str, float]]:
    """Fixed camera, board held by the gripper. Returns T_base_cam and the spread of the board pose in the TCP frame."""
    inv = [np.linalg.inv(T) for T in T_base_tcp]
    Rg, tg = _split(inv); Rt, tt = _split(T_cam_board)
    R, t = cv2.calibrateHandEye(Rg, tg, Rt, tt, method=METHODS[method])
    X = np.eye(4); X[:3, :3] = R; X[:3, 3] = t.ravel()
    return X, _spread([np.linalg.inv(A) @ X @ B for A, B in zip(T_base_tcp, T_cam_board)])


def rotation_diversity_deg(T_base_tcp: List[np.ndarray]) -> float:
    """Largest relative rotation between samples; hand-eye is ill-posed when the arm only translates (< ~30 deg)."""
    best = 0.0
    for i in range(len(T_base_tcp)):
        for j in range(i + 1, len(T_base_tcp)):
            R = T_base_tcp[i][:3, :3].T @ T_base_tcp[j][:3, :3]
            best = max(best, float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))))
    return best


def render_board(board, K: np.ndarray, T_cam_board: np.ndarray, size=(848, 480), ppm: int = 4000) -> np.ndarray:
    """Synthetic camera image of the board at a known pose (for tests and for checking the pipeline in the twin)."""
    sx, sy = board.getChessboardSize(); sq = board.getSquareLength()
    W, H = int(sx * sq * ppm), int(sy * sq * ppm)
    img = board.generateImage((W, H), marginSize=0)
    S = np.array([[1 / ppm, 0, 0], [0, 1 / ppm, 0], [0, 0, 1]])        # board image px -> board metres (OpenCV board frame: origin top-left, y down)
    Hm = K @ np.c_[T_cam_board[:3, 0], T_cam_board[:3, 1], T_cam_board[:3, 3]] @ S
    out = cv2.warpPerspective(img, Hm, size, flags=cv2.INTER_LINEAR, borderValue=255)
    return out
