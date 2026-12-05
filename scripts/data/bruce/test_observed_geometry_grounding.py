import unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np,torch
from observed_geometry_grounding import foot_centers,aligned_targets
from hjepa_geometry_cost import foot_bounds


class GeometryGroundingChecks(unittest.TestCase):
    def test_torch_fk_matches_existing_numpy_urdf_geometry(self):
        rng=np.random.default_rng(621);p=rng.normal(0,.15,(7,35));p[:,20:24]=rng.normal(size=(7,4));p[:,34]+=.35
        actual=foot_centers(torch.tensor(p,dtype=torch.float64)).numpy()
        bound=foot_bounds(p);expected=(bound[:,:,0]+bound[:,:,1])/2
        np.testing.assert_allclose(actual,expected,atol=1e-10)

    def test_foot_loss_has_finite_joint_and_translation_gradients(self):
        p=torch.zeros(1,35,dtype=torch.float64);p[:,20]=1;p[:,34]=.35;p.requires_grad_()
        loss=foot_centers(p).square().sum();loss.backward()
        self.assertTrue(torch.isfinite(p.grad).all());self.assertGreater(float(p.grad[:,:10].abs().sum()),0.)
        self.assertGreater(float(p.grad[:,32:35].abs().sum()),0.)

    def test_coarse_target_times_match_history_and_horizon(self):
        x=torch.arange(57).reshape(1,57,1)
        self.assertEqual(aligned_targets(x,3,3,12).flatten().tolist(),list(range(12,57,4)))
        with self.assertRaisesRegex(ValueError,'Incomplete'):aligned_targets(x[:,:56],3,3,12)


if __name__=='__main__':unittest.main()
