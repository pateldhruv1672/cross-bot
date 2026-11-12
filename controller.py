"""Damped-least-squares Cartesian controller for one xArm7 using the PhysX Jacobian (world frame)."""
import numpy as np
from scene import TCP_IN_GRIPPER_BASE

ARM_JOINTS = [f'joint{i}' for i in range(1, 8)]
GRIPPER_OPEN, GRIPPER_CLOSED = 0.0, 0.85   # drive_joint radians (xarm_gripper.urdf limits)


def qmul(a, b):
    w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
    return np.array([w1*w2-x1*x2-y1*y2-z1*z2, w1*x2+x1*w2+y1*z2-z1*y2, w1*y2-x1*z2+y1*w2+z1*x2, w1*z2+x1*y2-y1*x2+z1*w2])


def qconj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def qrot(q, v):
    return qmul(qmul(q, np.r_[0.0, v]), qconj(q))[1:]


def quat_err(q_target, q_now):
    """Rotation vector taking q_now to q_target, in world frame."""
    d = qmul(q_target, qconj(q_now))
    if d[0] < 0: d = -d
    s = np.linalg.norm(d[1:])
    return np.zeros(3) if s < 1e-9 else 2 * np.arctan2(s, d[0]) * d[1:] / s


def down_quat(yaw_rad):
    """Gripper approach (+z of gripper base) pointing to world -z, rotated by yaw about world z."""
    qy = np.array([np.cos(yaw_rad / 2), 0, 0, np.sin(yaw_rad / 2)])
    return qmul(qy, np.array([0.0, 1.0, 0.0, 0.0]))


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


class ArmController:
    def __init__(self, articulation, gripper_prim, damping=0.05, max_step=0.05):
        self.a = articulation; self.g = gripper_prim
        names = list(articulation.dof_names)
        self.arm_idx = [names.index(j) for j in ARM_JOINTS]
        self.grip_idx = [names.index('drive_joint')]
        self.link_row = list(articulation.link_names).index('xarm_gripper_base_link') - 1  # jacobian excludes the fixed root
        self.lam = damping; self.max_step = max_step
        lo, hi = articulation.get_dof_limits()
        self.lo = np.asarray(lo.numpy()).ravel()[self.arm_idx]; self.hi = np.asarray(hi.numpy()).ravel()[self.arm_idx]
        self.grip_cmd = GRIPPER_OPEN

    def q(self):
        return np.asarray(self.a.get_dof_positions().numpy()).ravel()

    def tcp_pose(self):
        p, o = self.g.get_world_poses()
        p = np.asarray(p.numpy()).ravel(); o = np.asarray(o.numpy()).ravel()
        return p + qrot(o, TCP_IN_GRIPPER_BASE), o, p

    def solve(self, pos_target, quat_target, rot_weight=0.6):
        """One DLS step from the current state; returns the joint target without applying it."""
        tcp, quat, base = self.tcp_pose()
        J = np.asarray(self.a.get_jacobian_matrices().numpy())[0, self.link_row][:, self.arm_idx]
        r = tcp - base
        Jv = J[:3] - skew(r) @ J[3:]
        Jt = np.vstack([Jv, J[3:] * rot_weight])
        e = np.r_[pos_target - tcp, quat_err(quat_target, quat) * rot_weight]
        dq = Jt.T @ np.linalg.solve(Jt @ Jt.T + self.lam ** 2 * np.eye(6), e)
        n = np.abs(dq).max()
        if n > self.max_step: dq *= self.max_step / n
        return np.clip(self.q()[self.arm_idx] + dq, self.lo, self.hi)

    def apply(self, arm_target, grip_drive):
        self.a.set_dof_position_targets(np.asarray(arm_target, float)[None, :], dof_indices=self.arm_idx)
        self.a.set_dof_position_targets(np.array([[float(grip_drive)]]), dof_indices=self.grip_idx)

    def step(self, pos_target, quat_target, rot_weight=0.6):
        tcp, quat, base = self.tcp_pose()
        J = np.asarray(self.a.get_jacobian_matrices().numpy())[0, self.link_row][:, self.arm_idx]
        r = tcp - base
        Jv = J[:3] - skew(r) @ J[3:]
        Jt = np.vstack([Jv, J[3:] * rot_weight])
        e = np.r_[pos_target - tcp, quat_err(quat_target, quat) * rot_weight]
        dq = Jt.T @ np.linalg.solve(Jt @ Jt.T + self.lam ** 2 * np.eye(6), e)
        n = np.abs(dq).max()
        if n > self.max_step: dq *= self.max_step / n
        q = self.q()[self.arm_idx]
        target = np.clip(q + dq, self.lo, self.hi)
        self.a.set_dof_position_targets(target[None, :], dof_indices=self.arm_idx)
        self.a.set_dof_position_targets(np.array([[self.grip_cmd]]), dof_indices=self.grip_idx)
        return target, np.linalg.norm(pos_target - tcp), np.linalg.norm(quat_err(quat_target, quat))
