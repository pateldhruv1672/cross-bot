import sys, yaml, copy, torch
ROOT = "/home/digital-twin-admin/Dhruv/xarm_bimanual"
from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
from curobo.types import JointState, GoalToolPose
def try_cfg(name, k):
    cfg = MotionPlannerCfg.create(robot={"robot_cfg": {"kinematics": k}}, scene_model={"cuboid": {"d": {"dims": [0.01]*3, "pose": [5,5,-5,1,0,0,0]}}}, use_cuda_graph=False)
    mp = MotionPlanner(cfg)
    q = torch.zeros(1, len(mp.joint_names), device="cuda"); q[0, :7] = torch.tensor([0.0, -0.6, 0.0, 1.0, 0.0, 1.6, 0.0])
    js = JointState.from_position(q, joint_names=mp.joint_names)
    st = mp.compute_kinematics(js); p = st.tool_poses.get_link_pose("link_tcp")
    pos = p.position.reshape(1,1,1,1,3).clone(); pos[..., 2] -= 0.05
    goal = GoalToolPose(tool_frames=mp.tool_frames, position=pos, quaternion=p.quaternion.reshape(1,1,1,1,4))
    ik = mp.ik_solver.solve_pose(goal, current_state=js)
    print(name, "joints", len(mp.joint_names), "ik success", bool(ik.success.any()), flush=True)
    del mp; torch.cuda.empty_cache()
def main():
    raw = yaml.safe_load(open(ROOT + "/configs/curobo/xarm7_gripper.yml"))["kinematics"]
    plan = yaml.safe_load(open(ROOT + "/configs/curobo/xarm7_gripper_planning.yml"))["robot_cfg"]["kinematics"]
    try_cfg("raw", copy.deepcopy(raw))
    k = copy.deepcopy(raw); k["lock_joints"] = {"drive_joint": 0.05}; try_cfg("raw+lock", k)
    k = copy.deepcopy(raw); k["cspace"] = plan["cspace"]; try_cfg("raw+cspace", k)
    k = copy.deepcopy(raw); k["collision_sphere_buffer"] = 0.006; try_cfg("raw+buffer", k)
    k = copy.deepcopy(plan); k.pop("extra_links"); k.pop("extra_collision_spheres"); k["collision_link_names"] = [l for l in k["collision_link_names"] if l != "attached_object"]
    k["grasp_contact_link_names"] = [l for l in k["grasp_contact_link_names"] if l != "attached_object"]; try_cfg("plan-attached", k)
    try_cfg("plan", copy.deepcopy(plan))
if __name__ == "__main__":
    main()
