import unittest
import numpy as np
from support_relative_preview import forward_support_reference


class SupportRelativeChecks(unittest.TestCase):
    def reference(self,phase=3):
        return phase,np.array([.17,.02,.35]),np.array([.02,-.04,0.]),np.array([-.1,.2,0.]),np.zeros((2,3)),np.zeros((2,3)),np.zeros((2,3)),[1]

    def test_only_second_swing_changes_and_zero_displacement_is_identity(self):
        measured=dict(feet=np.array([[0.,-.065,.025],[.24,.08,.025]]))
        for phase in [0,1,2,4]:
            r=self.reference(phase);out,shift=forward_support_reference(r,measured,[.20,.08,.025])
            self.assertIs(out,r);self.assertEqual(shift,0.)
        r=self.reference();out,shift=forward_support_reference(r,measured,measured['feet'][1])
        self.assertIs(out,r);self.assertEqual(shift,0.)

    def test_relative_com_error_preserved_without_foot_or_derivative_changes(self):
        r=self.reference();measured=dict(feet=np.array([[0.,-.065,.025],[.24,.08,.025]]))
        nominal=np.array([.20,.08,.025]);out,shift=forward_support_reference(r,measured,nominal)
        self.assertAlmostEqual(shift,.04)
        self.assertAlmostEqual(out[1][0]-measured['feet'][1,0],r[1][0]-nominal[0])
        np.testing.assert_array_equal(r[1],[.17,.02,.35])
        for k in [2,3,4,5,6,7]:np.testing.assert_array_equal(out[k],r[k])

    def test_translation_invariance_and_invalid_displacement(self):
        r=self.reference();m=dict(feet=np.array([[0.,-.065,.025],[.24,.08,.025]]))
        _,a=forward_support_reference(r,m,[.20,.08,.025])
        _,b=forward_support_reference(r,dict(feet=m['feet']+[1.,-.3,0.]),[1.20,-.22,.025])
        self.assertAlmostEqual(a,b)
        with self.assertRaises(ValueError):forward_support_reference(r,m,[-1.,0.,0.])


if __name__=='__main__':unittest.main()
