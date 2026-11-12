"""ROS 2 node: simulator topics -> the real Unitree state topics (/lowstate, /sportmodestate, /secondary_imu).

Inputs (simulator side, standard messages, published by the Isaac rig / controllers):
  /sim/<robot>/joint_states  sensor_msgs/JointState  (URDF joint names)
  /sim/<robot>/imu           sensor_msgs/Imu         (Go2 body IMU / G1 pelvis IMU; orientation = world attitude)
  /sim/<robot>/imu_torso     sensor_msgs/Imu         (G1 only -> /secondary_imu)
  /sim/<robot>/odom          nav_msgs/Odometry       (Go2: -> /sportmodestate position/velocity)
  /sim/<robot>/foot_force    std_msgs/Float32MultiArray (Go2: FR,FL,RR,RL in N; scaled by sim_scale_counts_per_newton)
Run with the system ROS python (needs unitree_go / unitree_hg from build_unitree_msgs.sh):
  source /opt/ros/jazzy/setup.bash && source ~/Dhruv/ros2_unitree_ws/install/setup.bash
  /usr/bin/python3 -m crossbot.sensors.unitree_state_node --robot go2 --rate 500
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import rclpy  # noqa: E402
from nav_msgs.msg import Odometry  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.qos import qos_profile_sensor_data  # noqa: E402
from sensor_msgs.msg import Imu, JointState  # noqa: E402
from std_msgs.msg import Float32MultiArray  # noqa: E402

from crossbot.sensors import unitree_state as us  # noqa: E402
from crossbot.sensors.specs import load_suite  # noqa: E402


class UnitreeStateNode(Node):
    def __init__(self, robot: str, rate: float):
        super().__init__(f"{robot}_unitree_state")
        self.robot, self.suite = robot, load_suite(robot)
        j = self.suite.joints
        self.order = [n + j.get("joint_name_suffix", "") for n in j["motor_order"]]
        self.js = self.imu = self.imu_t = self.odom = None
        self.ff = np.zeros(4)
        self.tick = 0
        p = f"/sim/{robot}"
        self.create_subscription(JointState, f"{p}/joint_states", lambda m: setattr(self, "js", m), qos_profile_sensor_data)
        self.create_subscription(Imu, f"{p}/imu", lambda m: setattr(self, "imu", m), qos_profile_sensor_data)
        if robot == "g1":
            from unitree_hg.msg import IMUState, LowState
            self.create_subscription(Imu, f"{p}/imu_torso", lambda m: setattr(self, "imu_t", m), qos_profile_sensor_data)
            self.pub_low = self.create_publisher(LowState, "/lowstate", 10)
            self.pub_sec = self.create_publisher(IMUState, "/secondary_imu", 10)
            self.LowState, self.IMUState = LowState, IMUState
        else:
            from unitree_go.msg import LowState, SportModeState
            self.create_subscription(Odometry, f"{p}/odom", lambda m: setattr(self, "odom", m), qos_profile_sensor_data)
            self.create_subscription(Float32MultiArray, f"{p}/foot_force",
                                     lambda m: setattr(self, "ff", np.asarray(m.data, float)), qos_profile_sensor_data)
            self.pub_low = self.create_publisher(LowState, "/lowstate", 10)
            self.pub_sport = self.create_publisher(SportModeState, "/sportmodestate", 10)
            self.LowState, self.SportModeState = LowState, SportModeState
            self.ff_scale = float(self.suite.sensors["foot_force"].spec.get("sim_scale_counts_per_newton", 1.0))
        self.create_timer(1.0 / rate, self.step)

    @staticmethod
    def _imu_dict(m: Imu):
        o, w, a = m.orientation, m.angular_velocity, m.linear_acceleration
        return us.imu_state([o.w, o.x, o.y, o.z], [w.x, w.y, w.z], [a.x, a.y, a.z])

    def step(self):
        if self.js is None or self.imu is None:
            return
        idx = {n: i for i, n in enumerate(self.js.name)}
        pick = lambda arr: [float(arr[idx[n]]) if n in idx and len(arr) > idx[n] else 0.0 for n in self.order]
        q, dq, tau = pick(self.js.position), pick(self.js.velocity), pick(self.js.effort)
        imu = self._imu_dict(self.imu)
        self.tick += 1
        if self.robot == "g1":
            self.pub_low.publish(us.fill_msg(self.LowState(), us.g1_lowstate(q, dq, tau, imu, self.tick)))
            if self.imu_t is not None:
                self.pub_sec.publish(us.fill_msg(self.IMUState(), self._imu_dict(self.imu_t)))
        else:
            counts = self.ff * self.ff_scale
            self.pub_low.publish(us.fill_msg(self.LowState(), us.go2_lowstate(q, dq, tau, imu, counts, self.tick)))
            if self.odom is not None:
                po, tw = self.odom.pose.pose.position, self.odom.twist.twist
                t = self.get_clock().now().nanoseconds * 1e-9
                d = us.sport_mode_state(t, imu, [po.x, po.y, po.z], [tw.linear.x, tw.linear.y, tw.linear.z],
                                        tw.angular.z, counts, po.z)
                self.pub_sport.publish(us.fill_msg(self.SportModeState(), d))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", choices=["g1", "go2"], required=True)
    ap.add_argument("--rate", type=float, default=500.0)
    a, rest = ap.parse_known_args()
    rclpy.init(args=rest)
    rclpy.spin(UnitreeStateNode(a.robot, a.rate))


if __name__ == "__main__":
    main()
