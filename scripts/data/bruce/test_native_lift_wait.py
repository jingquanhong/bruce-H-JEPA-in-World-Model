import unittest
import numpy as np
from native_lift_wait import lift_wait_velocity


class LiftWaitChecks(unittest.TestCase):
    def test_regulates_twenty_five_mm_error_without_relaxing_four_mm_gate(self):
        omega=5.18
        feet=np.array([[.01,-.09,0.],[.008,.073,0.]])
        position=np.array([.05,-.05,.367]);target=np.array([.05975,-.08707])
        velocity=np.r_[omega*(target+np.array([-.0143,.0251])-position[:2]),0.]
        initial=position[:2]+velocity[:2]/omega-target
        max_acc=0.
        for _ in range(175):
            ref,goal,detail=lift_wait_velocity(position,velocity,target,feet,omega)
            acceleration=50*(ref[:2]-position[:2])+10*(goal[:2]-velocity[:2])
            max_acc=max(max_acc,float(np.max(abs(acceleration))))
            position[:2]+=velocity[:2]*.002+.5*acceleration*.002**2
            velocity[:2]+=acceleration*.002
        error=position[:2]+velocity[:2]/omega-target
        self.assertLess(abs(error[1]),.004)
        self.assertLess(abs(error[0]),.025)
        self.assertLess(max_acc,2.)
        self.assertLess(np.linalg.norm(error),np.linalg.norm(initial))

    def test_requested_cop_stays_in_double_support_polygon(self):
        from native_crossing_feedback import DCMStandingReference as D
        feet=np.array([[0.,-.07,0.],[0.,.07,0.]])
        _,_,detail=lift_wait_velocity(np.array([.2,.3,.4]),np.zeros(3),np.zeros(2),feet,5.)
        hull=D.support_hull(feet);cop=np.array(detail['cop'])
        np.testing.assert_allclose(D.project(cop,hull),cop,atol=1e-14)
        self.assertLessEqual(max(abs(np.array(detail['acceleration']))),2.)


if __name__=='__main__':unittest.main()
