import unittest
import numpy as np
from skill_macro_actions import encode,NAMES


class SkillMacroCausalityChecks(unittest.TestCase):
    def setUp(self):
        self.config=dict(height=.04,depth=.05,near=.08,obstacle_width=.1,obstacle_y_min=-.19,obstacle_y_max=-.08,
            clearance=.06,margin=.065,final_width=.13,final_capture_lateral_margin=.012)

    def test_unselected_past_is_identical_for_both_candidates(self):
        times=np.arange(137,145)*.02
        np.testing.assert_array_equal(encode(self.config,'cross',times,2.9),encode(self.config,'bypass',times,2.9))

    def test_future_action_requires_no_future_sensor_or_motor_command(self):
        future=encode(self.config,'cross',2.9+np.arange(100)*.02,2.9)
        self.assertEqual(future.shape,(100,len(NAMES)));self.assertTrue((future[:,0]==1).all())
        np.testing.assert_allclose(future[:,2],.9+np.arange(100)*.02,atol=2e-7)

    def test_unknown_geometry_is_not_given_before_preparation(self):
        value=encode(self.config,'cross',np.array([0.,1.,1.8]),2.9)
        self.assertFalse(value.any())

    def test_true_shape_placement_cannot_replace_missing_observed_edges(self):
        self.config.pop('obstacle_y_min')
        with self.assertRaisesRegex(ValueError,'Observed'):encode(self.config,'cross',np.array([2.9]),2.9)


if __name__=='__main__':unittest.main()
