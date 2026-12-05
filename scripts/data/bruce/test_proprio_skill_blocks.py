import unittest
import torch
from proprio_skill_blocks import ProprioSkillBlock


class PhysicalReadoutTest(unittest.TestCase):
    def test_visual_context_cannot_change_physical_prediction_or_gradient(self):
        torch.manual_seed(42)
        head = ProprioSkillBlock()
        context = torch.randn(2, 3, 99, requires_grad=True)
        actions = torch.randn(2, 4, 99)
        macros = torch.randn(2, 4, 15)
        times = torch.arange(1, 5)*.08
        altered = context.detach().clone()
        altered[..., :64] = torch.randn(2, 3, 64)*1000
        one = head(context, actions, macros, times)[..., -35:]
        two = head(altered, actions, macros, times)[..., -35:]
        self.assertTrue(torch.equal(one, two))
        one.square().sum().backward()
        self.assertEqual(float(context.grad[..., :64].abs().max()), 0.)
        self.assertGreater(float(context.grad[..., -35:].abs().sum()), 0.)


if __name__ == '__main__':
    unittest.main()
