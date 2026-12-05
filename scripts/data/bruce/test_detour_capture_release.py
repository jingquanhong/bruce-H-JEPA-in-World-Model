import copy
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from diagonal_detour_tasks import DiagonalDetourTasks,DetourLanding


class DetourReleaseChecks(unittest.TestCase):
    def make(self):
        tasks=DiagonalDetourTasks.__new__(DiagonalDetourTasks)
        tasks.plan=object();tasks.landing=DetourLanding.__new__(DetourLanding)
        tasks.landing.lateral_limits=np.array([[-.05,.2],[-.05,.2]])
        tasks.config=SimpleNamespace(diagonal_release_after_far=True,near=.08,depth=.05,obstacle_y_max=-.08)
        tasks.reference_origin=np.zeros(3);tasks.strategy_events=[]
        tasks.sole_boxes=[np.array([[x,y,z] for x in (-.04,.06) for y in (-.01,.01) for z in (-.025,0.)])]*2
        return tasks

    def update(self,tasks,x):
        est=dict(right_ankle_position=np.array([x,-.04,.025]),right_foot_rot_matrix=np.eye(3))
        with patch('native_crossing_tasks.NativeCrossingTasks.update',return_value={}):
            tasks.update(est,{},3.8)

    def test_toe_past_far_does_not_release_heel(self):
        tasks=self.make();self.update(tasks,.12)
        self.assertFalse(tasks.landing.capture_route_clear)
        self.assertGreater(tasks.landing.lateral_limits[0,0],-.1)

    def test_whole_sole_past_observed_far_releases_capture(self):
        tasks=self.make();self.update(tasks,.181)
        self.assertTrue(tasks.landing.capture_route_clear)
        self.assertEqual(tasks.landing.lateral_limits[0,0],-.2)
        self.assertEqual(tasks.strategy_events[-1]['kind'],'capture_route_clearance')

    def test_return_toward_obstacle_restores_constraint_and_clone_is_independent(self):
        tasks=self.make();self.update(tasks,.19)
        clone=copy.deepcopy(tasks);self.update(clone,.15)
        self.assertFalse(clone.landing.capture_route_clear)
        self.assertTrue(tasks.landing.capture_route_clear)


if __name__=='__main__':unittest.main()
