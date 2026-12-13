"""Capture continuous cuRobo reference episodes and export diagnostic LeRobot v3 RGB.

One Isaac Sim process, multiple station cells, one planner connection, a single
LeRobot writer. This is the reference for the Isaac Lab port, not that port.
See docs/datasets/COFFEE_V2.md for the temporal contract and limitations.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
CAMS = ('bird_eye', 'left_wrist', 'right_wrist')
TASK = 'Make one coffee and place the open cup on the tray using both arms.'
STAGES = ('to_spout', 'press_one_cup', 'wait_brew', 'to_handover', 'handover_to_tray')
LAYOUTS = 'docs/assets/tray_support/flat_v1/mt_check/layouts.json'
REPO = 'local/crossbot-coffee-v2-diagnostic'


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def dump(path, value):
    with path.open('x', encoding='utf-8') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def capture(args):
    # Use the same reviewed expert options as the North Star expert baseline.
    from tools.eval.northstar.make_plan import FIX
    ids = args.scenes
    require(1 <= len(ids) <= 8 and len(ids) == len(set(ids)) and min(ids) >= 0,
            'Supply 1 to 8 distinct nonnegative scene indices per batch')
    require(0 < args.port < 65536, 'Invalid cuRobo port')
    require('L0' in {x['id'] for x in load(ROOT / LAYOUTS)['layouts']}, 'Missing L0')
    plan = {'batch': 0, 'note': 'Continuous open-cup scripted diagnostic', 'tables': [
        dict(layout='L0', task='cup_place', variant='make_coffee', index=i, scale=1.0,
             label=f'coffee_v2_reference_{i}', role='real', fix=FIX) for i in ids]}
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    dump(out / 'plan.json', plan)
    cmd = ['./isaac.sh', 'tools/datagen/multitable.py', '--stage', 'batch', '--tables', str(len(ids)),
           '--table-plan', str(out / 'plan.json'), '--layouts', LAYOUTS, '--then-tray', '--open-cup',
           '--physics', 'cpu', '--min-avail-gib', '12', '--planner-host', args.host,
           '--port', str(args.port), '--out', str(out)]
    dump(out / 'capture.json', dict(command=cmd, backend='isaac-sim-reference',
                                    planner='single-service', training_eligible=False))
    if args.command == 'plan':
        print(out / 'plan.json')
        return
    asset = ROOT / 'envs/coffee_lab/assets/simready/espresso_visual/D00154/simready_usd'
    require(asset.is_dir() and any(asset.rglob('*.usd*')), 'Missing physical machine: no proxy allowed')
    require(shutil.disk_usage(out).free >= (10 + 4 * len(ids)) * 2**30, 'Insufficient staging space')
    avail = next(int(l.split()[1]) for l in Path('/proc/meminfo').read_text().splitlines()
                 if l.startswith('MemAvailable:'))
    require(avail >= 25 * 2**20, 'Need 25 GiB available RAM before startup')
    env = dict(os.environ, CROSSBOT_TRAY_SUPPORT='flat_v2')
    env.pop('CROSSBOT_MACHINE_POSE', None)
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)
    summary = load(out / 'batch_000/summary.json')
    require(len(summary['episodes']) == len(ids), 'Missing attempts: inspect sampler log')
    require(not summary['stats']['kit_error_count'] and not summary['stats']['stop_reason'],
            'Batch interrupted or renderer errors; quarantine all cells')
    print(json.dumps(summary['stats'], indent=2))


def vector(row, field):
    x = np.asarray([v for arm in ('left', 'right') for v in
                    [*row[field][arm]['q'], row[field][arm]['gripper']]], dtype=np.float32)
    require(x.shape == (16,) and np.isfinite(x).all(), 'Bad bimanual vector')
    return x


def inspect_episode(d, result):
    from crossbot.datasets.lerobot_export import load_episode
    ep = load_episode(d)
    m, rows, man = ep['meta'], ep['rows'], ep['manifest']
    require(man and man['success'] and not man.get('writer_error'), 'Incomplete manifest')
    require(m['variant'] == 'make_coffee' and m['robot'] == 'xarm7_bimanual', 'Wrong task')
    require(m.get('expert_type') == 'curobo_scripted' and m.get('target_source') == 'privileged',
            'Unexpected expert or target source')
    require((m.get('cup_asset') or {}).get('id') == 'D00864' and m.get('tray_support') == 'flat_v2',
            'Wrong cup or tray')
    require(result.get('machine_collision_model') == 'wand_split_v1', 'Machine collision model mismatch')
    fixes = m['multitable']['machine_asset_fixes']
    require(any('EspressoMesh/physicsScene' in p for p in fixes['deactivated_stray_physics_scenes'])
            and any('EspressoMesh/part_00' in p for p in fixes['removed_nested_articulation_roots']),
            'Unverified espresso asset')
    require(result.get('ok') and result.get('recorded'), 'Failed or unrecorded attempt')
    stages = result.get('stages', [])
    require(all(s.get('ok') for s in stages) and
            tuple(s['stage'] for s in stages if s['stage'] != 'arm_a_clear') == STAGES,
            'Missing, unordered or failed coffee stage')
    require(len(rows) == man['frames'] == len(ep['frames']) and len(rows) > 1, 'Incomplete episode')
    require(m['record_hz'] == 15 and set(m['cameras']) == set(CAMS), 'Changed camera contract')
    require(np.allclose(np.diff([r['t_sim'] for r in rows]), 1/15, atol=1e-5, rtol=0),
            'Simulator clock gap')
    for i, row in enumerate(rows):
        require(row['i'] == i == int(ep['frames'][i].stem), 'Frame index mismatch')
        require(all(abs(row['t_sensor'][cam] - row['t_sim']) < 1e-5 for cam in CAMS), 'Clock mismatch')
        vector(row, 'arms')
        vector(row, 'action')
    brew = [i for i,r in enumerate(rows) if r.get('phase') == 'wait_brew']
    require(brew and brew[-1] - brew[0] + 1 == len(brew), 'Missing or interrupted brew interval')
    return ep, brew


def windows(length, history, horizon, stride):
    """Local anchors including the final target, never spanning adjacent episodes."""
    require(min(history, horizon, stride) > 0, 'Invalid window parameters')
    return range(max(0, length - (history - 1 + horizon) * stride))


def export(args):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    out = args.out.resolve()
    require(not out.exists(), 'Output exists: use a fresh directory')
    summary = load(args.batch / 'summary.json')
    require(not summary['stats']['kit_error_count'] and not summary['stats']['stop_reason'],
            'Renderer error or simulation abort')
    selected, rejected, seeds = [], [], set()
    for result in summary['episodes']:
        d = args.batch / f"t{result['table']}__{result['episode']}"
        if not result.get('ok'):
            rejected.append({'episode': d.name, 'failure': result.get('failure')})
            continue
        ep, brew = inspect_episode(d, result)
        seed = ep['meta']['seed']
        require(seed not in seeds, 'Duplicate scene seed')
        seeds.add(seed)
        selected.append((ep, brew))
    require(selected, 'No completed reference episodes')
    names = [f'{a}_{j}' for a in ('left', 'right') for j in
             [*(f'joint{i}' for i in range(1, 8)), 'gripper']]
    feats = {key: dict(dtype='float32', shape=(16,), names=names.copy())
             for key in ('observation.state', 'action')}
    for cam in CAMS:
        feats[f'observation.images.{cam}'] = dict(dtype='video', shape=(480,848,3),
                                                  names=['height','width','channels'])
    for key in ('aux.wait_brew', 'aux.excluded_from_training'):
        feats[key] = dict(dtype='int64', shape=(1,), names=None)
    ds = LeRobotDataset.create(repo_id=REPO, root=out, fps=15, robot_type='xarm7_bimanual',
                               features=feats, use_videos=True, image_writer_threads=4)
    records = []
    for j, (ep, brew) in enumerate(selected):
        rows, m, spans = ep['rows'], ep['meta'], []
        for i, row in enumerate(rows[:-1]):
            # Action is the endpoint command of the NEXT sample interval, not
            # the last target already applied at the observation timestamp.
            frame = {'task': TASK, 'observation.state': vector(row, 'arms'),
                     'action': vector(rows[i+1], 'action'),
                     'aux.wait_brew': np.array([int(row['phase']=='wait_brew')], np.int64),
                     'aux.excluded_from_training': np.ones(1, np.int64)}
            if not spans or spans[-1]['phase'] != row['phase'] or spans[-1]['stage'] != row['stage']:
                spans.append(dict(phase=row['phase'], stage=row['stage'], start=i, stop=i+1))
            spans[-1]['stop'] = i+1
            with np.load(ep['frames'][i], allow_pickle=False) as z:
                for cam in CAMS:
                    rgb = np.ascontiguousarray(z[cam+'_rgb'][..., :3])
                    require(rgb.dtype==np.uint8 and rgb.shape==(480,848,3), 'Bad RGB frame')
                    frame[f'observation.images.{cam}'] = rgb
            ds.add_frame(frame)
        ds.save_episode(parallel_encoding=True)
        records.append(dict(episode_index=j, scene_index=m['index'], seed=m['seed'],
                            commit=m.get('code',{}).get('commit'), frames=len(rows)-1,
                            terminal_source_frame=len(rows)-1, source=ep['dir'].name,
                            manifest_sha256=hashlib.sha256((ep['dir']/'manifest.json').read_bytes()).hexdigest(),
                            phases=spans, brew_frames=len(brew), training_eligible=False,
                            valid_roll5_windows=len(windows(len(rows)-1,3,5,5))))
    ds.finalize()
    meta = load(out/'meta/info.json')
    require(meta['codebase_version']=='v3.0', 'Not a LeRobot v3.0 dataset')
    check = LeRobotDataset(REPO, root=out)
    require(check.num_episodes==len(records) and len(check)==sum(e['frames'] for e in records),
            'Unexpected frame/episode count')
    base = 0
    for j, (ep, brew) in enumerate(selected):
        for fi in sorted({0, brew[0], brew[-1], len(ep['rows'])-2}):
            item = check[base + fi]
            require(int(item['episode_index'])==j and int(item['frame_index'])==fi, 'Wrong index')
            require(int(item['aux.excluded_from_training']) == 1, 'Exclusion flag lost')
            require(int(item['aux.wait_brew']) == int(ep['rows'][fi]['phase']=='wait_brew'), 'Brew tag mismatch')
            for key, idx, field in [('observation.state',fi,'arms'),('action',fi+1,'action')]:
                require(np.allclose(item[key].numpy(),vector(ep['rows'][idx],field),atol=1e-6,rtol=0),
                        f'Incorrect {key} at {j}:{fi}')
            for cam in CAMS:
                require(tuple(item[f'observation.images.{cam}'].shape)==(3,480,848), 'Bad decoded shape')
        base += len(ep['rows'])-1
    dump(out/'meta/coffee_v2.json', dict(diagnostic=True, training_eligible=False,
          action_alignment='target at t+1; not full 120 Hz trace',
          sampled_loader_check='first, brew boundaries, last', episodes=records, rejected=rejected))
    print(json.dumps(dict(version=meta['codebase_version'], frames=base, episodes=len(records),
                          brew_frames=[e['brew_frames'] for e in records], rejected=len(rejected),
                          training_eligible=False, sampled_loader_check='pass')), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest='command', required=True)
    for name in ('plan', 'capture'):
        p = sub.add_parser(name)
        p.add_argument('--scenes', type=int, nargs='+', required=True)
        p.add_argument('--host', default='127.0.0.1')
        p.add_argument('--port', type=int, default=18736)
        p.add_argument('--out', type=Path, required=True)
        p.set_defaults(fn=capture)
    p = sub.add_parser('export')
    p.add_argument('--batch', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.set_defaults(fn=export)
    args = ap.parse_args()
    args.fn(args)


if __name__ == '__main__':
    main()
