"""Control-equation and lift-before-forward regression checks; no robot I/O."""
import unittest
import numpy as np
from model_based_crossing import CrossingPlan
from native_dcm_landing import DCMLanding


class LandingChecks(unittest.TestCase):
    def test_first_offset_reaches_second_capture_point(self):
        w=5.2;T=.5;width=.13;xi=.02
        first=xi+width*np.exp(-w*T)
        final=first+(xi-first)*np.exp(w*T)
        self.assertAlmostEqual(first-final,width)

    def test_horizontal_lift_clearance_curve_is_preserved_before_replanning(self):
        p=CrossingPlan(np.array([0.,0.,.35]),np.array([[.02,-.07,.025],[-.01,.07,.025]]),
            far=.13,height=.04,clearance=.02,landing_margin=.065,transfer=1.,swing=.5,middle=0.,
            second_swing=.5,swing_profile='cycloid',x_delay=.18)
        landing=DCMLanding(p,adaptive_x=True)
        for t in np.arange(1.,1.155,.002):
            ref=p.sample(t)
            measured=dict(time=t,com=ref[1],velocity=ref[2],feet=ref[4],support_feet=ref[4])
            out=landing.sample(t,ref,measured)
            np.testing.assert_allclose(out[4][:,0],ref[4][:,0],atol=1e-12)
            np.testing.assert_allclose(out[5][:,0],ref[5][:,0],atol=1e-12)
            self.assertGreaterEqual(landing.landing_y[1],ref[4][0,1]+.045-1e-12)


if __name__=='__main__':unittest.main()
