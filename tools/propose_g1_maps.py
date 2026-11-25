"""Generate NON-APPROVED mapping candidates from actual Isaac /status DOFs.

Usage: python tools/propose_g1_maps.py --status status.json
Inspect every axis, hand convention, camera and limit in simulation before enabling.
"""
import argparse
import json
from pathlib import Path

ARMS = [f'{side}_{suffix}_joint' for side in ('left', 'right') for suffix in (
    'shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow',
    'wrist_roll', 'wrist_pitch', 'wrist_yaw')]
HANDS = [f'{side}_{suffix}_joint' for side in ('left', 'right') for suffix in (
    'thumb_metacarpal', 'thumb_proximal', 'index_proximal',
    'middle_proximal', 'ring_proximal', 'pinky_proximal')]


def propose(joints):
    arms = [v for v in ARMS if v in joints]
    hands = [v for v in HANDS if v in joints]
    return {'approved': False, 'camera_key_map': {'observation.images.head_stereo_left': 'g1_head_left'},
            'arm_state_joint_names': arms, 'hand_state_joint_names': hands,
            'arm_representation': 'relative_joint_rad',
            'arm_action_joint_names': arms,
            'hand_action_calibration': [
                {'approved': False, 'joint_name': name, 'scale_rad': None, 'offset_rad': None,
                 'note': 'VERIFY BrainCo channel index, tilt/spread convention, actuator direction and joint limits'}
                for name in hands],
            'warnings': {'missing_arms': sorted(set(ARMS) - set(arms)),
                         'missing_hands': sorted(set(HANDS) - set(hands)),
                         'gr00t_hand_channel_order_may_differ_from_revo2_usd': True}}

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--status', required=True)
    p.add_argument('--output', default='configs/groot_input_map.candidate.json')
    a = p.parse_args()
    payload = json.loads(Path(a.status).read_text())
    joints = payload['g1_revo2']['joints']
    result = propose(joints)
    Path(a.output).write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result['warnings'], indent=2))
    print('Candidate only; DO NOT approve without validation:', a.output)
