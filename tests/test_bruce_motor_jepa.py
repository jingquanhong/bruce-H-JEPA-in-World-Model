import unittest
import torch
from bruce_motor_jepa import MotorJEPA


class SensorJEPAContract(unittest.TestCase):
    def test_matched_architecture_parameter_budget(self):
        h=MotorJEPA(True);f=MotorJEPA(False)
        self.assertEqual(sum(p.numel() for p in h.parameters()),sum(p.numel() for p in f.parameters()))
        self.assertEqual(sum(p.numel() for p in h.parameters()),259546)

    def test_known_actions_and_history_only_inputs_are_not_mutated(self):
        torch.manual_seed(1);m=MotorJEPA(True)
        h=torch.randn(2,3,3,30);a=torch.randn(2,16,30);s=torch.tensor([0.,1.])
        before_h,before_a=h.clone(),a.clone();p,z=m(h,a,s)
        self.assertEqual(p.shape,(2,3,30));self.assertEqual(len(z),3)
        self.assertTrue(torch.equal(h,before_h));self.assertTrue(torch.equal(a,before_a))
        # A later command cannot affect a shorter-horizon prediction.
        altered=a.clone();altered[:,4:]+=100.
        p2,_=m(h,altered,s)
        torch.testing.assert_close(p[:,:2],p2[:,:2])


if __name__=='__main__':unittest.main()
