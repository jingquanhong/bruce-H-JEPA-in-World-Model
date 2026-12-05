import unittest
from types import SimpleNamespace
import numpy as np
from native_dcm_landing import DCMLanding
from model_based_crossing import CaptureLanding


class EarlySecondCaptureChecks(unittest.TestCase):
    def test_initial_capture_uses_full_swing_and_is_continuous(self):
        feet=np.array([[.2,-.08,.025],[.2,.11,.025]])
        plan=SimpleNamespace(feet2=feet,feet1=feet,ends=np.array([1.,1.5,1.5,2.,3.6]),omega=5.,second_swing=.5)
        controller=DCMLanding(plan,early_second_capture=True)
        reference=(3,np.array([.18,.02,.36]),np.zeros(3),np.zeros(3),feet,np.zeros((2,3)),np.zeros((2,3)),[1])
        measured=dict(com=np.array([.18,.02,.36]),velocity=np.array([.3,.38,0.]),time=0.,support_feet=feet,feet=feet)
        result=controller.sample(1.5,reference,measured)
        xi=.02+.38/5.;target=.11+(xi-.11)*np.exp(5.*.51)
        self.assertAlmostEqual(controller.landing_y[0],target)
        np.testing.assert_array_equal(result[4][0],feet[0])
        np.testing.assert_array_equal(result[5][0],0.)
        np.testing.assert_array_equal(result[6][0],0.)
        start,duration,coeff=controller.segments[0]
        end=CaptureLanding.evaluate(coeff,duration,duration)
        np.testing.assert_allclose(end,[target,0,0],atol=1e-12)


if __name__=='__main__':unittest.main()
