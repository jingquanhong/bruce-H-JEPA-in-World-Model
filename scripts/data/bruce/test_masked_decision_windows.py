import unittest
import numpy as np
from masked_decision_windows import decision_windows, indices


class DecisionWindowChecks(unittest.TestCase):
    def test_early_terminated_episode_still_contributes_at_actual_decision(self):
        # Ends4.0s, so no complete2s window can begin at decision2.9s.
        windows=decision_windows(200,2.9)
        self.assertIn(145,windows.tolist())
        history,target,mask=indices(145,200,3,25)
        np.testing.assert_array_equal(history,[137,141,145])
        self.assertEqual(int(mask.sum()),13)
        self.assertTrue((target[mask]<200).all())
        self.assertTrue((target[~mask]>=200).all())

    def test_no_outcome_label_or_terminal_state_repetition_is_needed(self):
        now=decision_windows(160,2.9)[-1]
        self.assertEqual(now,155)
        history,target,mask=indices(now,160,3,25)
        np.testing.assert_array_equal(history,[147,151,155])
        np.testing.assert_array_equal(target[mask],[159])
        self.assertEqual(int(mask.sum()),1)

    def test_unobserved_future_has_zero_loss_and_gradient(self):
        import torch
        from masked_decision_windows import masked_average
        values=torch.tensor([[2.,1.e9],[3.,5.]],requires_grad=True)
        mask=torch.tensor([[True,False],[True,True]])
        loss=masked_average(values,mask)
        self.assertAlmostEqual(float(loss),3.)
        loss.backward()
        torch.testing.assert_close(values.grad,torch.tensor([[.5,0.],[.25,.25]]))


if __name__=='__main__':unittest.main()
