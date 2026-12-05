import unittest
import numpy as np
import torch
from controller_profile_blocks import ControllerProfileBlock, profile, PROFILE_NAMES


class ProfileTest(unittest.TestCase):
    def test_only_declared_controller_fields_can_affect_encoding(self):
        config = dict(terminal_controller='exponential', final_capture_lateral_margin=.012)
        one = profile(config)
        two = profile(dict(config, shape='hidden_shape', seed=13, success=True, mass_scale=1.9))
        np.testing.assert_array_equal(one, two)
        self.assertEqual(len(one), len(PROFILE_NAMES))
        self.assertEqual(list(one[:3]), [0., 1., 0.])

    def test_missing_profile_rejected_and_visual_gradient_zero(self):
        h = ControllerProfileBlock()
        z = torch.randn(2, 3, 99, requires_grad=True)
        a, m, t = torch.randn(2, 4, 99), torch.randn(2, 4, 15), torch.arange(1, 5)*.08
        with self.assertRaises(ValueError):
            h(z, a, m, t)
        h.profile = torch.tensor(np.stack([profile({}), profile(dict(terminal_controller='exponential'))]))
        h(z, a, m, t)[..., -35:].square().sum().backward()
        self.assertEqual(float(z.grad[..., :64].abs().max()), 0.)
        self.assertGreater(float(z.grad[..., -35:].abs().sum()), 0.)


if __name__ == '__main__':
    unittest.main()
