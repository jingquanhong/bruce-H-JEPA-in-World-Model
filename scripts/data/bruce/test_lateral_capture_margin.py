import unittest
from types import SimpleNamespace
import numpy as np
from native_dcm_landing import DCMLanding


class CaptureMarginChecks(unittest.TestCase):
    def sample(self,margin,constrained=False):
        feet=np.array([[.2,-.065,.024],[.2,.065,.024]])
        plan=SimpleNamespace(omega=5.3,ends=np.array([1.,1.5,1.5,2.,3.6]),second_swing=.5,feet1=feet,feet2=feet)
        landing=DCMLanding(plan,lateral_capture_margin=margin)
        if constrained:landing.lateral_limits=np.array([[-.06,.2],[-.06,.2]])
        xi=.065+(-.065-.065)*np.exp(-5.3*.26)
        ref=(3,np.array([.2,xi,.35]),np.zeros(3),np.zeros(3),feet,np.zeros((2,3)),np.zeros((2,3)),[1])
        measured=dict(com=np.array([.2,xi,.35]),velocity=np.zeros(3),feet=feet,support_feet=feet,time=1.75)
        landing.sample(1.75,ref,measured)
        return landing.landing_y[0]

    def test_margin_moves_final_capture_outward(self):
        self.assertAlmostEqual(self.sample(.012)-self.sample(0.),-.012)

    def test_obstacle_side_bound_has_priority_over_capture_margin(self):
        self.assertGreaterEqual(self.sample(.012,True),-.06)


if __name__=='__main__':unittest.main()
