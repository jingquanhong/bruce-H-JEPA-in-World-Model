import unittest
import numpy as np
from native_swing_velocity import consistent_swing_velocity
from native_crossing_feedback import TerminalBalanceReference


class RecoveryChecks(unittest.TestCase):
    def test_damped_unloaded_recovery_stays_finite_at_rank_deficient_ik(self):
        class Kinematics:
            def legFK(self,*args):
                values=[None]*34;values[8]=np.zeros(3);values[14]=np.eye(3)
                values[10]=np.c_[np.eye(3),np.zeros((3,2))];values[15]=np.zeros((3,5))
                return values
        args=(Kinematics(),np.zeros(10),0,np.eye(3),np.zeros(3),np.zeros(3),np.array([.01,.01,-.08]),np.eye(3),np.zeros(3))
        with self.assertRaisesRegex(RuntimeError,'singularity'):consistent_swing_velocity(*args)
        v=consistent_swing_velocity(*args,damped=True)
        self.assertTrue(np.isfinite(v).all())
        from bruce_hardware_frames import NATIVE_DH_TO_BEAR
        self.assertLessEqual(np.max(abs(NATIVE_DH_TO_BEAR[:5,:5]@v)),6.)

    def test_terminal_capture_recovers_planned_height_after_upward_landing(self):
        balance=TerminalBalanceReference(5.3,height_target=.35)
        feet=np.array([[.2,-.065,.024],[.2,.065,.024]])
        balance.sample(0.,np.array([.21,0.,.38]),np.array([0.,0.,.01]),feet)
        position,velocity,acceleration=balance.sample(.6,np.array([.21,0.,.36]),np.zeros(3),feet)
        self.assertAlmostEqual(position[2],.35)
        self.assertAlmostEqual(velocity[2],0.)
        self.assertAlmostEqual(acceleration[2],0.)


if __name__=='__main__':unittest.main()
