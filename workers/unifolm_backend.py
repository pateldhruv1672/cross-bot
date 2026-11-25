"""Adapter for Unitree's ORIGINAL UnifoLM-VLA FastAPI /act inference server.

Unlike a made-up predict_action API, this wire format follows
unitreerobotics/unifolm-vla/deployment/model_server/run_real_eval_server.py:
  POST /act {"encoded": json_numpy.dumps({"observations":[...]})}
The upstream server decodes numpy arrays and returns a JSON-encoded action chunk.

This module NEVER sends commands to a robot. All target mapping is opt-in.
"""
from __future__ import annotations
import json
import math
from urllib.request import Request, urlopen


def validate_unifolm_config(config):
    if config.get('approved') is not True:
        raise ValueError('UnifoLM G1 configuration is NOT approved')
    representation = config.get('action_representation')
    if representation not in ('absolute_joint_rad', 'calibrated_joint_channels'):
        raise ValueError('UnifoLM action representation not verified')
    if not config.get('state_joint_names') or not config.get('action_joint_names'):
        raise ValueError('UnifoLM missing exact checkpoint state/action mapping')
    if len(config['state_joint_names']) != len(set(config['state_joint_names'])):
        raise ValueError('Duplicate UnifoLM state names')
    if len(config['action_joint_names']) != len(set(config['action_joint_names'])):
        raise ValueError('Duplicate UnifoLM action names')
    if not config.get('camera_key_map', {}).get('full_image'):
        raise ValueError('UnifoLM full_image camera has no configured Isaac mount')
    if config.get('revo2_retargeting_approved') is not True:
        raise ValueError('No verified UnifoLM-to-Revo2 retargeting; do not assume Dex hands match')
    if representation == 'calibrated_joint_channels':
        specs = config.get('action_calibration', [])
        if len(specs) != len(config['action_joint_names']) or not all(x.get('approved') is True for x in specs):
            raise ValueError('Missing approved UnifoLM per-channel action calibration')
        if any(not isinstance(x.get('scale'), (float, int)) or not isinstance(x.get('offset'), (float, int)) for x in specs):
            raise ValueError('Missing channel scale/offset')
    if not config.get('joint_limits_rad'):
        raise ValueError('No configured joint limits for UnifoLM targets')
    missing = set(config['action_joint_names']) - set(config['joint_limits_rad'])
    if missing:
        raise ValueError('Missing target limits: ' + ','.join(sorted(missing)))


def map_unifolm_action(action_chunk, config):
    """Pure contract validation; input is a decoded numeric action array."""
    import numpy as np
    validate_unifolm_config(config)
    actions = np.asarray(action_chunk, dtype=np.float64)
    if actions.ndim == 3 and actions.shape[0] == 1:
        actions = actions[0]
    if actions.ndim == 1:
        actions = actions[None, :]
    if actions.ndim != 2 or actions.shape[0] < 1:
        raise ValueError(f'Unexpected UnifoLM action chunk shape: {actions.shape}')
    if actions.shape[1] != len(config['action_joint_names']):
        raise ValueError(f'UnifoLM action dimension {actions.shape[1]} does not match mapped '
                         f"{len(config['action_joint_names'])} joints")
    if not np.isfinite(actions).all():
        raise ValueError('Nonfinite UnifoLM action')
    row = actions[0].copy()
    if config['action_representation'] == 'calibrated_joint_channels':
        for i, channel in enumerate(config['action_calibration']):
            if not math.isfinite(float(channel['scale'])) or not math.isfinite(float(channel['offset'])):
                raise ValueError('Invalid UnifoLM calibration scalar')
            if 'raw_min' not in channel or 'raw_max' not in channel:
                raise ValueError('Missing raw channel limits')
            if not (channel['raw_min'] <= float(row[i]) <= channel['raw_max']):
                raise ValueError('UnifoLM raw channel outside allowed range')
            row[i] = float(row[i]) * channel['scale'] + channel['offset']
    targets = dict(zip(config['action_joint_names'], map(float, row)))
    for name, value in targets.items():
        lower, upper = config['joint_limits_rad'][name]
        if not (math.isfinite(lower) and math.isfinite(upper) and lower <= value <= upper):
            raise ValueError(f'UnifoLM action outside calibrated limits: {name}')
    return {'joint_targets': targets, 'model': config.get('model', 'unitreerobotics/UnifoLM-VLA-Base'),
            'action_chunk_length': int(actions.shape[0]), 'raw_action': actions[0].tolist(),
            'backend': 'unitree_official_unifolm'}


def predict_unifolm(obs, instruction, config, endpoint, unpack_image, gather_named_state):
    """Return validated *first* command from official UnifoLM inference server.

    Requires json_numpy in the proxy env, and the upstream official server
    running with a checkpoint and compatible unnorm_key. No mocked output.
    """
    import json_numpy
    import numpy as np
    validate_unifolm_config(config)
    if not endpoint or not endpoint.rstrip('/').endswith('/act'):
        raise ValueError('Provide the official UnifoLM server URL ending in /act')
    image = unpack_image(obs, config['camera_key_map']['full_image'])
    state = gather_named_state(obs, config['state_joint_names'])
    entry = {'full_image': np.asarray(image, dtype=np.uint8),
             'state': np.asarray(state, dtype=np.float32),
             'instruction': instruction}
    for upstream_key, sim_camera in config['camera_key_map'].items():
        if 'wrist' in upstream_key:
            entry[upstream_key] = np.asarray(unpack_image(obs, sim_camera), dtype=np.uint8)
    if config.get('task_name'):
        # Only set when upstream checkpoint contains matching norm statistics.
        entry['task_name'] = config['task_name']
    request_body = json.dumps({'encoded': json_numpy.dumps({'observations': [entry]})}).encode()
    request = Request(endpoint, data=request_body,
                      headers={'Content-Type': 'application/json'}, method='POST')
    with urlopen(request, timeout=float(config.get('timeout_s', 120))) as response:
        raw_response = json.load(response)
    if isinstance(raw_response, str):
        if raw_response == 'error':
            raise ValueError('Official UnifoLM server returned error; inspect its logs')
        action_chunk = json_numpy.loads(raw_response)
    else:
        action_chunk = json_numpy.loads(json.dumps(raw_response))
    return map_unifolm_action(action_chunk, config)
