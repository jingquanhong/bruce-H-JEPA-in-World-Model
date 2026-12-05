import unittest
import torch
from skill_block_predictor import SkillBlockPredictor, training_view


class SkillBlockChecks(unittest.TestCase):
    def test_all_rates_have_same_latest_observation_and_exact_future_targets(self):
        raw = torch.arange(109, dtype=torch.float32)[None,:,None].expand(1,-1,99)
        actions = torch.arange(109, dtype=torch.float32)[None,:,None].expand(1,-1,15)
        for level, steps in ((1,100),(2,12),(3,25)):
            stride = 2**(level-1)
            z = raw[:,::stride]
            a = torch.arange(z.shape[1],dtype=torch.float32)[None,:,None].expand(1,-1,99)
            view = training_view(z,a,actions,level,steps)
            self.assertEqual(float(view['context'][0,-1,0]),8.)
            torch.testing.assert_close(view['target'][0,:,0],8+stride*torch.arange(1,steps+1,dtype=torch.float32))
            self.assertEqual(float(view['actions'][0,0,0]),8//stride)
            self.assertAlmostEqual(float(view['macros'][0,0,0]),8+(stride-1)/2)
        with self.assertRaisesRegex(ValueError,'never pad'):
            training_view(raw[:,:20],raw,actions,1,100)

    def test_residual_block_with_zero_network_is_current_state_not_future_truth(self):
        head=SkillBlockPredictor()
        for parameter in head.net.parameters():
            parameter.data.zero_()
        context=torch.randn(2,3,99)
        prediction=head(context,torch.randn(2,25,99),torch.randn(2,25,15),torch.arange(1,26)*.08)
        torch.testing.assert_close(prediction,context[:,-1:].expand(-1,25,-1))


if __name__=='__main__':unittest.main()
