// rl_sar policy bridge: runs fan-ziqi/rl_sar's OWN inference code (RL::InitRL, ComputeObservation,
// ObservationBuffer history, model runtime, ComputeOutput, joint_mapping) for one policy config and exchanges
// LowState-like frames with a simulator over stdin/stdout. No robot transport; simulation use only.
//
// Frame in  (34 float32): cmd[x, y, yaw], imu quaternion[w, x, y, z], gyroscope[3] (body), q[12], dq[12]
//                         with joints in Unitree SDK motor order (FR, FL, RR, RL x hip, thigh, calf).
// Frame out (60 float32): actions[12] (policy order), q_target[12], kp[12], kd[12], tau[12] (SDK motor order),
//                         i.e. exactly what RL_Real::SetCommand would put into LowCmd plus rl_sar's PD torque.
// The step mirrors RL_Real::GetState + RL_Real::RunModel + RLFSMState::RLControl + RL_Real::SetCommand
// (rl_sar src/rl_sar/src/rl_real_go2.cpp) with the network transport replaced by the frame exchange.
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

#include "rl_sdk.hpp"

class SimRL : public RL
{
public:
    std::vector<float> Forward() override
    {
        // Same body as RL_Real::Forward (rl_real_go2.cpp).
        std::vector<float> clamped_obs = this->ComputeObservation();
        std::vector<float> actions;
        if (!this->params.Get<std::vector<int>>("observations_history").empty())
        {
            this->history_obs_buf.insert(clamped_obs);
            this->history_obs = this->history_obs_buf.get_obs_vec(this->params.Get<std::vector<int>>("observations_history"));
            actions = this->model->forward({this->history_obs});
        }
        else
        {
            actions = this->model->forward({clamped_obs});
        }
        if (!this->params.Get<std::vector<float>>("clip_actions_upper").empty() && !this->params.Get<std::vector<float>>("clip_actions_lower").empty())
        {
            return clamp(actions, this->params.Get<std::vector<float>>("clip_actions_lower"), this->params.Get<std::vector<float>>("clip_actions_upper"));
        }
        return actions;
    }
    void GetState(RobotState<float> *) override {}
    void SetCommand(const RobotCommand<float> *) override {}
};

static bool read_frame(std::vector<float> &buf)
{
    return std::fread(buf.data(), sizeof(float), buf.size(), stdin) == buf.size();
}

int main(int argc, char **argv)
{
    if (argc < 2)
    {
        std::cerr << "usage: rl_sar_bridge <robot>/<config>   e.g. go2/himloco" << std::endl;
        return 2;
    }
    std::cout.rdbuf(std::cerr.rdbuf());  // rl_sar logs to std::cout; keep stdout for frames only
    SimRL rl;
    std::string cfg = argv[1];
    rl.robot_name = cfg.substr(0, cfg.find('/'));
    rl.config_name = cfg.substr(cfg.find('/') + 1);
    rl.InitRL(cfg);
    const int n = rl.params.Get<int>("num_of_dofs");
    const auto mapping = rl.params.Get<std::vector<int>>("joint_mapping");
    const auto kp = rl.params.Get<std::vector<float>>("rl_kp");
    const auto kd = rl.params.Get<std::vector<float>>("rl_kd");
    std::fprintf(stderr, "RL_SAR_BRIDGE_READY %s dofs=%d obs_dims=%zu\n", cfg.c_str(), n, rl.obs_dims.size());
    std::fflush(stderr);
    std::vector<float> in(10 + 2 * n), out(5 * n);
    while (read_frame(in))
    {
        // RL_Real::GetState: policy index i reads SDK motor joint_mapping[i].
        for (int i = 0; i < n; ++i)
        {
            rl.robot_state.motor_state.q[i] = in[10 + mapping[i]];
            rl.robot_state.motor_state.dq[i] = in[10 + n + mapping[i]];
        }
        rl.robot_state.imu.quaternion = {in[3], in[4], in[5], in[6]};
        rl.robot_state.imu.gyroscope = {in[7], in[8], in[9]};
        rl.control.x = in[0];
        rl.control.y = in[1];
        rl.control.yaw = in[2];
        // RL_Real::RunModel
        rl.episode_length_buf += 1;
        rl.obs.ang_vel = rl.robot_state.imu.gyroscope;
        rl.obs.commands[0] = rl.control.x;
        rl.obs.commands[1] = rl.control.y;
        rl.obs.commands[2] = rl.control.yaw;
        rl.obs.base_quat = rl.robot_state.imu.quaternion;
        rl.obs.dof_pos = rl.robot_state.motor_state.q;
        rl.obs.dof_vel = rl.robot_state.motor_state.dq;
        rl.obs.actions = rl.Forward();
        rl.ComputeOutput(rl.obs.actions, rl.output_dof_pos, rl.output_dof_vel, rl.output_dof_tau);
        // RLFSMState::RLControl + RL_Real::SetCommand: motor_cmd[joint_mapping[i]] = (q, kp, kd)
        for (int i = 0; i < n; ++i)
        {
            out[i] = rl.obs.actions[i];
            out[n + mapping[i]] = rl.output_dof_pos[i];
            out[2 * n + mapping[i]] = kp[i];
            out[3 * n + mapping[i]] = kd[i];
            out[4 * n + mapping[i]] = rl.output_dof_tau[i];
        }
        if (std::fwrite(out.data(), sizeof(float), out.size(), stdout) != out.size()) break;
        std::fflush(stdout);
    }
    return 0;
}
