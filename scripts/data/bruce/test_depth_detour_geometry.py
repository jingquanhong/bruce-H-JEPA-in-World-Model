"""Observed lateral geometry must move with calibrated depth, not a shape ID."""
import unittest
import numpy as np
from depth_obstacle_map import from_depth


class DepthDetourGeometry(unittest.TestCase):
    def test_lateral_translation_of_depth_scene_changes_bypass_edge(self):
        depth=np.ones((100,100));depth[55:79,20:31]=.96
        k=np.array([[200.,0.,0.],[0.,200.,50.],[0.,0.,1.]])
        transform=np.diag([1.,-1.,-1.,1.]);transform[2,3]=1.
        first=from_depth(depth,k,transform,depth_noise_std=0.)
        transform[1,3]=.07
        second=from_depth(depth,k,transform,depth_noise_std=0.)
        for key in ['y_min','y_max','center_y']:
            self.assertAlmostEqual(second.envelope[key]-first.envelope[key],.07,places=10)
        self.assertAlmostEqual(second.envelope['height'],first.envelope['height'],places=10)
        self.assertFalse(second.diagnostics['uses_shape_parameters'])


if __name__=='__main__':unittest.main()
