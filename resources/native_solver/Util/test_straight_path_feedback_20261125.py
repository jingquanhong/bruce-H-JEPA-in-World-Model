import math
import unittest
import numpy as np
from straight_path_feedback import StraightPathFeedback


class FeedbackTests(unittest.TestCase):
    def test_left_drift_corrects_right_in_both_travel_directions(self):
        for vx in (-.08, .08):
            c = StraightPathFeedback(); c.reset(np.zeros(3), 0.)
            c.sample([0., .04, 0.], [vx, .04, 0.], 1, .24)
            correction, diagnostic = c.sample([0., .04, 0.], [vx, .04, 0.], -1, .24)
            self.assertLess(correction, 0.)
            self.assertTrue(diagnostic['paired'])

    def test_opposing_sway_cancels(self):
        c = StraightPathFeedback(); c.reset(np.zeros(3), 0.)
        c.sample([0., .03, 0.], [0., .1, 0.], 1, .24)
        correction, _ = c.sample([0., -.03, 0.], [0., -.1, 0.], -1, .24)
        self.assertAlmostEqual(correction, 0.)

    def test_rotated_start_frame(self):
        c = StraightPathFeedback(); c.reset([1., 2., 0.], math.pi / 2)
        c.sample([.95, 2., 0.], [-.04, .08, 0.], 1, .24)
        correction, d = c.sample([.95, 2., 0.], [-.04, .08, 0.], -1, .24)
        self.assertAlmostEqual(d['lateral_error_m'], .05)
        self.assertLess(correction, 0.)

    def test_limits_and_reset(self):
        c = StraightPathFeedback(); c.reset(np.zeros(3), 0.)
        previous = 0.
        for n in range(20):
            value, _ = c.sample([0., 1., 0.], [0., 1., 0.], 1 if n % 2 else -1, .24)
            self.assertLessEqual(abs(value), .015 + 1e-12)
            self.assertLessEqual(abs(value - previous), .03 * .24 + 1e-12)
            previous = value
        c.reset(np.zeros(3), 0.)
        self.assertEqual(c.correction, 0.)
        self.assertFalse(c.sides)

    def test_invalid_data_rejected(self):
        c = StraightPathFeedback(); c.reset(np.zeros(3), 0.)
        for dt in (0., -.1, 1., float('nan')):
            with self.assertRaises(ValueError):
                c.sample(np.zeros(3), np.zeros(3), 1, dt)
        with self.assertRaises(ValueError):
            c.sample([float('nan'), 0., 0.], np.zeros(3), 1, .24)


if __name__ == '__main__':
    unittest.main()
