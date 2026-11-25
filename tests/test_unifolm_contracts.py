import json
import unittest
import numpy as np
from workers.unifolm_backend import map_unifolm_action, validate_unifolm_config
from tools.propose_g1_maps import ARMS, HANDS, propose


class UnifolmContractTests(unittest.TestCase):
    def setUp(self):
        self.cfg = {
            'approved': True, 'revo2_retargeting_approved': True,
            'camera_key_map': {'full_image': 'g1_head_left'},
            'state_joint_names': ARMS + HANDS,
            'action_joint_names': ['left_shoulder_pitch_joint', 'left_elbow_joint'],
            'action_representation': 'absolute_joint_rad',
            'joint_limits_rad': {'left_shoulder_pitch_joint': [-1, 1],
                                 'left_elbow_joint': [-1, 1]},
        }

    def test_valid_action_chunk_maps_first_step(self):
        r = map_unifolm_action(np.array([[0.1, -0.2], [0.3, -0.4]]), self.cfg)
        self.assertEqual(r['joint_targets']['left_elbow_joint'], -0.2)
        self.assertEqual(r['action_chunk_length'], 2)

    def test_no_unapproved_retargeting(self):
        self.cfg['revo2_retargeting_approved'] = False
        with self.assertRaises(ValueError):
            map_unifolm_action(np.array([[0.1, 0.2]]), self.cfg)

    def test_action_dimension_mismatch(self):
        with self.assertRaises(ValueError):
            map_unifolm_action(np.zeros((16, 26)), self.cfg)

    def test_reject_nonfinite_and_over_limit(self):
        for row in ([float('nan'), 0], [2.0, 0]):
            with self.assertRaises(ValueError):
                map_unifolm_action([row], self.cfg)

    def test_unconfigured_refused(self):
        with self.assertRaises(ValueError):
            validate_unifolm_config({'approved': False})

    def test_usd_mapping_proposal_remains_unapproved(self):
        c = propose(ARMS + HANDS)
        self.assertFalse(c['approved'])
        self.assertEqual(len(c['arm_state_joint_names']), 14)
        self.assertEqual(len(c['hand_state_joint_names']), 12)
        self.assertTrue(all(not item['approved'] for item in c['hand_action_calibration']))


if __name__ == '__main__':
    unittest.main()
