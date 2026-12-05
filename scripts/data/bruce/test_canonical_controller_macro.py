import unittest
import numpy as np
from canonical_controller_macro import canonicalize


class CanonicalControllerChecks(unittest.TestCase):
    def test_equivalent_far_face_has_identical_macro_after_canonicalization(self):
        a=np.zeros((100,15),dtype='f4');a[:,3]=.04;a[:,4]=.055;a[:,5]=.08
        b=a.copy();b[:,4]=.065;b[:,5]=.07
        np.testing.assert_allclose(canonicalize(a),canonicalize(b),rtol=0,atol=2e-8)
        np.testing.assert_allclose(canonicalize(a)[:,4:6].sum(1),a[:,4:6].sum(1),atol=1e-8)

    def test_does_not_invent_preparation_or_change_other_controller_parameters(self):
        a=np.arange(15,dtype='f4')[None]/100;a[0,3]=0
        np.testing.assert_array_equal(canonicalize(a),a)
        a[0,3]=.04;b=canonicalize(a)
        np.testing.assert_array_equal(np.delete(a,[4,5],axis=-1),np.delete(b,[4,5],axis=-1))


if __name__=='__main__':unittest.main()
