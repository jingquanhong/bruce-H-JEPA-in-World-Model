import unittest,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from model_based_crossing import CrossingPlan
from native_crossing_tasks import NativeCrossingTasks


class MeasuredLaunchChecks(unittest.TestCase):
    def test_preview_uses_nonzero_initial_velocity_and_constrained_support(self):
        feet=np.array([[0.,-.07,.024],[0.,.07,.024]])
        velocity=np.array([.01,0.,0.])
        p=CrossingPlan(np.array([.025,-.05,.35]),feet,far=.13,landing_margin=.05,
            transfer=0.,swing=.36,second_swing=.35,middle=0.,cop_outward_bias=0.,initial_velocity=velocity)
        ref=p.sample(0.)
        np.testing.assert_allclose(ref[2],velocity,atol=1e-5)
        np.testing.assert_allclose(ref[1],[.025,-.05,.35],atol=1e-5)
        self.assertEqual(p.cop_outward_bias,0.)
        self.assertLess(p.residual,1e-4)

    def test_launch_timing_tracks_measured_dcm_instead_of_a_fixed_old_pose(self):
        root=Path(__file__).resolve().parents[3]
        cfg=json.loads((root/'output/bruce_repair_20261129/integrated_native_v2/config.json').read_text())
        cfg.update(measured_support_launch=True,second_swing=.35,margin=.05)
        fixture=json.loads((root/'output/bruce_repair_20261129/integrated_native_v2/fixture.json').read_text())
        est={k:np.asarray(v,dtype=float) for k,v in fixture['ESTIMATOR_STATE'].items()}
        est['com_position']=np.array([.025,-.05,.35]);est['com_velocity']=np.array([.01,0.,0.])
        for k,y in [('right',-.07),('left',.07)]:
            est[k+'_ankle_position']=np.array([0.,y,.024]);est[k+'_foot_position']=np.array([0.,y,0.])
        tasks=NativeCrossingTasks(SimpleNamespace(**cfg),fixture['PLANNER_COMMAND']);tasks.initialize_hold(est)
        tasks.hold_ready=True;tasks.prepare(est)
        self.assertEqual(tasks.plan.ends[0],0.)
        self.assertTrue(.25<=tasks.plan.swing<=.55)
        np.testing.assert_allclose(tasks.plan.com0,est['com_position'])
        np.testing.assert_allclose(tasks.plan.velocity0,est['com_velocity'])
        self.assertEqual(tasks.plan.cop_outward_bias,0.)

    def test_capture_launch_adjusts_landing_while_preserving_crossing_distance(self):
        root=Path(__file__).resolve().parents[3]
        cfg=json.loads((root/'output/bruce_repair_20261129/integrated_native_v2/config.json').read_text())
        cfg.update(measured_support_launch=True,launch_capture_footprints=True,swing=.35,second_swing=.4,margin=.05)
        fixture=json.loads((root/'output/bruce_repair_20261129/integrated_native_v2/fixture.json').read_text())
        est={k:np.asarray(v,dtype=float) for k,v in fixture['ESTIMATOR_STATE'].items()}
        est['com_position']=np.array([.025,-.05,.35]);est['com_velocity']=np.array([.01,0.,0.])
        for k,y in [('right',-.07),('left',.07)]:
            est[k+'_ankle_position']=np.array([0.,y,.024]);est[k+'_foot_position']=np.array([0.,y,0.])
        tasks=NativeCrossingTasks(SimpleNamespace(**cfg),fixture['PLANNER_COMMAND']);tasks.initialize_hold(est)
        tasks.hold_ready=True;tasks.prepare(est)
        self.assertAlmostEqual(tasks.plan.swing,.35)
        self.assertAlmostEqual(tasks.plan.feet1[1,0],.18)
        self.assertAlmostEqual(tasks.plan.feet2[0,0],.195)
        omega=tasks.plan.omega;xi=-.05
        expected=-.07+(xi+.07)*np.exp(omega*.35)+.065*np.exp(-omega*.4)
        self.assertAlmostEqual(tasks.plan.feet1[1,1],expected)
        self.assertGreater(abs(tasks.plan.feet1[1,1]-.07),.001)
        self.assertAlmostEqual(tasks.plan.feet1[1,1]-tasks.plan.feet2[0,1],.13)


if __name__=='__main__':unittest.main()
