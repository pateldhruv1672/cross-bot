"""Fit cuRobo collision spheres for one xArm-7 + gripper with cuRobo's RobotBuilder (MorphIt), memory-logged.

Run under a hard memory cap (tools/datagen/fit_spheres.sh). The stock tutorial CLI with --compute-metrics grew past
8-35 GB on the GB10; this driver fits without the builder's metrics pass and computes coverage metrics per link with
cuRobo's own metrics function afterwards, one link at a time.
"""
import argparse, json, os, resource, sys, time
from pathlib import Path
import numpy as np, torch

def rss():
    return int(open('/proc/self/status').read().split('VmRSS:')[1].split()[0]) // 1024


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--urdf', required=True); ap.add_argument('--asset-path', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--density', type=float, default=1.0); ap.add_argument('--collision-samples', type=int, default=300)
    ap.add_argument('--refit', nargs='*', default=None, help='LINK:DENSITY ... refit these links of an existing --out config')
    a = ap.parse_args()
    if a.refit:
        np.random.seed(7); torch.manual_seed(7)
        from curobo.robot_builder import RobotBuilder
        b = RobotBuilder.from_config(a.out)
        for spec in a.refit:
            ln, dens = spec.split(':')
            sph = b.refit_link_spheres(ln, sphere_density=float(dens))
            print(f'[fit] refit {ln} density {dens}: {len(sph)} spheres rss={rss()} MB', flush=True)
        b.compute_collision_matrix(prune_collisions=True, num_samples=a.collision_samples)
        cfg = b.build(); b.save(cfg, a.out); print('[fit] saved', a.out, flush=True); return
    np.random.seed(7); torch.manual_seed(7)
    from curobo.robot_builder import RobotBuilder
    t0 = time.time()
    b = RobotBuilder(urdf_path=a.urdf, asset_path=a.asset_path, tool_frames=['link_tcp'])
    print(f'[fit] builder ready rss={rss()} MB', flush=True)
    b.fit_collision_spheres(sphere_density=a.density, compute_metrics=False, clip_links={'link_base': ('z', 0.0)})
    print(f'[fit] spheres {b.num_spheres} on {len(b.collision_link_names)} links rss={rss()} MB t={time.time()-t0:.0f}s', flush=True)
    b.compute_collision_matrix(prune_collisions=True, num_samples=a.collision_samples)
    print(f'[fit] collision matrix {len(b.collision_matrix)} rss={rss()} MB', flush=True)
    cfg = b.build(); b.save(cfg, a.out)
    print(f'[fit] saved {a.out} maxrss={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024} MB t={time.time()-t0:.0f}s', flush=True)


if __name__ == '__main__':      # guard: cuRobo spawns worker processes that re-import this module
    main()
