import unittest
import numpy as np
from exponential_capture_reference import ExponentialCaptureReference


class ExponentialChecks(unittest.TestCase):
    def test_horizontal_reference_has_constant_capture_point(self):
        w=5.3;ref=ExponentialCaptureReference(w,height_target=.35)
        p=np.array([.25,.04,.355]);v=np.array([.03,-.24,.15]);feet=np.array([[.24,0.,.024],[.25,.08,.024]])
        xi=p[:2]+v[:2]/w
        for t in [0.,.1,.3,.8]:
            c,cv,ca=ref.sample(t,p,v,feet)
            np.testing.assert_allclose(c[:2]+cv[:2]/w,xi)
            np.testing.assert_allclose(ca[:2],-w*cv[:2])

    def test_upward_actual_landing_velocity_does_not_raise_the_standing_reference(self):
        ref=ExponentialCaptureReference(5.3,height_target=.35,vertical_mode='planned_hold')
        for t in [0.,.1,.3]:
            c,v,a=ref.sample(t,np.array([.2,0.,.36]),np.array([0.,0.,.2]),np.array([[.2,-.06,.024],[.2,.06,.024]]))
            self.assertEqual(c[2],.35);self.assertEqual(v[2],0.);self.assertEqual(a[2],0.)


if __name__=='__main__':unittest.main()
