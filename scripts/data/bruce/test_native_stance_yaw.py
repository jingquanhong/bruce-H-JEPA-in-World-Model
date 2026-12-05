import unittest
import numpy as np
from native_stance_yaw import wrap_stance_yaw_constraint


class StanceYawChecks(unittest.TestCase):
    def test_hold_is_inside_dynamics_and_reference_does_not_follow_drift(self):
        leg=dict(joint_positions=np.zeros(10),joint_velocities=np.zeros(10));phase=[0]
        original=(np.arange(26*28).reshape(26,28),np.zeros(26),np.ones(26))
        wrapped=wrap_stance_yaw_constraint(lambda:original,lambda:leg,lambda:phase[0])
        A,l,u=wrapped()
        np.testing.assert_array_equal(A[:26],original[0]);self.assertEqual(A.shape,(28,28))
        self.assertEqual(A[26,6],1.);self.assertEqual(A[27,11],1.)
        leg['joint_positions'][5]=-.3;leg['joint_velocities'][5]=-.5
        A,l,u=wrapped();self.assertEqual(l[27],20.);self.assertEqual(u[27],20.)
        phase[0]=1;A,l,u=wrapped();self.assertTrue(np.isneginf(l[27]));self.assertTrue(np.isposinf(u[27]))
        self.assertEqual(l[26],u[26])
        phase[0]=2;A,l,u=wrapped();self.assertTrue(np.isneginf(l[26]));self.assertEqual(l[27],20.)

    def test_preparation_scope_never_relocks_a_landed_swing(self):
        phase=[0];leg=dict(joint_positions=np.zeros(10),joint_velocities=np.zeros(10))
        wrapped=wrap_stance_yaw_constraint(lambda:(np.zeros((26,28)),np.zeros(26),np.ones(26)),lambda:leg,lambda:phase[0],preparation_only=True)
        _,l,u=wrapped();np.testing.assert_array_equal(l[-2:],0.)
        phase[0]=1;_,l,u=wrapped();self.assertTrue(np.isneginf(l[-2:]).all())
        phase[0]=0;_,l,u=wrapped();self.assertTrue(np.isposinf(u[-2:]).all())


if __name__=='__main__':unittest.main()
