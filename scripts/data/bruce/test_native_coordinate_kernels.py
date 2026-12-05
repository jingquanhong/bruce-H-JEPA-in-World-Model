import unittest
import numpy as np
from bruce_hardware_frames import urdf_to_native,native_to_urdf,native_jacobian
from native_coordinate_kernels import native_to_urdf_state,urdf_to_native_state


class CoordinateChecks(unittest.TestCase):
    def test_random_postures_velocities_match_reference_and_roundtrip(self):
        rng=np.random.default_rng(117)
        for _ in range(100):
            q=rng.uniform(-.6,.6,10);dq=rng.uniform(-2,2,10)
            native,velocity=urdf_to_native_state(q,dq)
            np.testing.assert_allclose(native,urdf_to_native(q),atol=1e-14)
            np.testing.assert_allclose(velocity,native_jacobian(q)@dq,atol=1e-14)
            restored,restored_v=native_to_urdf_state(native,velocity)
            np.testing.assert_allclose(restored,native_to_urdf(native),atol=1e-14)
            np.testing.assert_allclose(restored,q,atol=1e-14)
            np.testing.assert_allclose(restored_v,dq,atol=1e-13)


if __name__=='__main__':unittest.main()
