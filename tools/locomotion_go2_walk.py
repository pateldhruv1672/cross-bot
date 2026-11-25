"""Standalone Go2 locomotion test using Isaac Sim's own bundled, zero-install
Go2FlatTerrainPolicy (isaacsim.robot.policy.examples). Verified: walks a
clean, stable multi-meter trajectory under a forward velocity command.

Run with Isaac Sim's own python, e.g.:
    /c/Users/Dhruv/.conda/envs/env_isaaclab_beta/python.exe tools/locomotion_go2_walk.py
"""
import argparse

from isaacsim import SimulationApp

parser = argparse.ArgumentParser()
parser.add_argument("--vx", type=float, default=1.5, help="Forward command velocity (m/s)")
parser.add_argument("--steps", type=int, default=1000, help="Number of physics steps (200Hz)")
args = parser.parse_args()

simulation_app = SimulationApp({"headless": True})

from isaacsim.core.api import World
from isaacsim.core.deprecation_manager import import_module
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.robot.policy.examples.robots import Go2FlatTerrainPolicy
from isaacsim.storage.native import get_assets_root_path

SimulationManager.set_backend("torch")
SimulationManager.set_physics_sim_device("cuda")

world = World(stage_units_in_meters=1.0, physics_dt=0.005, rendering_dt=0.02)
assets_root = get_assets_root_path()
add_reference_to_stage(
    usd_path=assets_root + "/Isaac/Environments/Grid/default_environment.usd", prim_path="/World/ground"
)

go2 = Go2FlatTerrainPolicy(prim_path="/World/Go2", position=[0, 0, 0.5])
world.reset()
go2.initialize()
go2.post_reset()

torch = import_module("torch")
command = torch.tensor([args.vx, 0.0, 0.0], device="cuda")


def pos_list(p):
    return p.numpy().reshape(-1).tolist()


start_pos, _ = go2.robot.get_world_poses()
print("START_POS:", pos_list(start_pos))

for i in range(args.steps):
    go2.forward(1.0 / 200.0, command)
    world.step(render=False)
    if i % 200 == 0:
        pos, _ = go2.robot.get_world_poses()
        print(f"step={i} pos={pos_list(pos)}")

end_pos, _ = go2.robot.get_world_poses()
print("END_POS:", pos_list(end_pos))
simulation_app.close()
