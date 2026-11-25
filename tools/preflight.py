"""Runtime preflight: verify actual Isaac bridge, VLA service identities, camera input and mapping.

Not a benchmark and does NOT command any robot joints. All errors fail closed.
"""
import argparse
import json
import sys
from pathlib import Path
from urllib.request import urlopen


def get(url):
    with urlopen(url, timeout=30) as r:
        return json.load(r)


def check(sim_url, robots, endpoints):
    status = get(sim_url.rstrip('/') + '/status')
    if not status.get('scene_ready'):
        raise RuntimeError('Isaac scene not ready')
    for name, config in robots.items():
        sim_robot = config.get('sim_robot', name)
        available = status.get(sim_robot, {}).get('joints', [])
        if not available:
            raise RuntimeError(f'Isaac {sim_robot} missing joint articulation')
        if name == 'g1_revo2' or name == 'g1_unifolm':
            n_hand = sum(('thumb_' in j or '_proximal_joint' in j) for j in available)
            if n_hand < 12:
                raise RuntimeError(f'G1 USD does not expose expected Revo2 hand joints ({n_hand} found)')
        endpoint = endpoints.get(name)
        if config.get('policy') and not endpoint:
            raise RuntimeError(f'{name}: missing policy worker endpoint')
        if endpoint:
            h = get(endpoint.rstrip('/') + '/health')
            if not h.get('healthy') or not h.get('mapping_approved'):
                raise RuntimeError(f'{name}: model unhealthy or mapping not approved')
            if h.get('model') != config['policy'] or h.get('kind') != config['policy_backend']:
                raise RuntimeError(f'{name}: wrong policy worker/model ({h})')
        obs = get(sim_url.rstrip('/') + f'/observe?robot={sim_robot}')
        if config.get('policy') and not obs.get('images_png_base64'):
            raise RuntimeError(f'{name}: Isaac camera frames unavailable')
        print('PASS:', name, 'joints=', len(available),
              'cameras=', list(obs.get('images_png_base64', {})),
              'model=', config.get('policy'))
    return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--sim-url', default='http://127.0.0.1:8765')
    p.add_argument('--registry', default='configs/robots.json')
    p.add_argument('--endpoints', default='configs/policy_endpoints.local.json')
    p.add_argument('--robots', nargs='+', default=['g1_revo2', 'g1_unifolm'])
    args = p.parse_args()
    configs = json.loads(Path(args.registry).read_text())['embodiments']
    endpoints = json.loads(Path(args.endpoints).read_text())
    check(args.sim_url, {r: configs[r] for r in args.robots}, endpoints)

if __name__ == '__main__':
    main()
