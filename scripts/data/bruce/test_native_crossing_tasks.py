import json,unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from native_crossing_tasks import NativeCrossingTasks,contact_safe_sample_time

ROOT=Path(__file__).resolve().parents[3]


class ObservableTasksChecks(unittest.TestCase):
    def make(self,clamp=True):
        cfg=json.loads((ROOT/'output/bruce_observable_crossing_20261128/controller_config.json').read_text())
        cfg['feedback_prediction_ms']=6.
        fixture=json.loads((ROOT/'output/bruce_5cm_deployment_20261127/restored_native_balance/complete_fixture.json').read_text())
        tasks=NativeCrossingTasks(SimpleNamespace(**cfg),fixture['PLANNER_COMMAND'],clamp)
        est={k:np.asarray(v,dtype=float) for k,v in fixture['ESTIMATOR_STATE'].items()}
        return tasks,est

    def test_prepare_is_required_and_hold_does_not_step(self):
        tasks,est=self.make()
        command=tasks.update(est,{},0.)
        self.assertEqual(command['phase'][0],0.)
        self.assertEqual(command['mode'][0],0.)
        with self.assertRaises(RuntimeError):tasks.update(est,{},.002,active=True)

    def test_prediction_cannot_enter_double_support_before_touchdown(self):
        for clamp,expected_phase in ((True,2),(False,0)):
            tasks,est=self.make(clamp);tasks.prepare(est)
            tasks.plan_clock=tasks.plan.ends[3]-.002;tasks.gate_passed={0,1,2}
            est['foot_contacts']=np.array([0.,0.,1.,1.])
            command=tasks.update(est,{},4.,active=True)
            self.assertEqual(command['phase'][0],expected_phase)
            self.assertNotIn(3,tasks.gate_passed)
            self.assertGreater(tasks.gate_wait,0.)

    def test_prediction_cannot_bypass_lift_off_gate(self):
        plan=SimpleNamespace(ends=np.array([1.,1.5,1.5,2.,3.6]))
        self.assertLess(contact_safe_sample_time(plan,.998,1.004,set()),1.)
        self.assertEqual(contact_safe_sample_time(plan,.998,1.004,{0}),1.004)
        self.assertLess(contact_safe_sample_time(plan,1.498,1.504,{0}),1.5)
        self.assertEqual(contact_safe_sample_time(plan,1.498,1.504,{0,1,2}),1.504)

    def test_pre_balance_shift_waits_for_controller_and_finishes_before_preview(self):
        tasks,est=self.make();tasks.hold_shift=.012;tasks.hold_delta=np.array([.012,0.,-.01]);tasks.hold_ready=False
        origin=est['com_position'].copy()
        command=tasks.update(est,{},0.,balance_ready=False)
        np.testing.assert_allclose(command['com_position'],origin)
        with self.assertRaises(RuntimeError):tasks.prepare(est)
        tasks.update(est,{},4.,balance_ready=True)
        command=tasks.update(est,{},4.4,balance_ready=True)
        np.testing.assert_allclose(command['com_position'],origin+[.006,0.,-.005])
        command=tasks.update(est,{},4.81,balance_ready=True)
        np.testing.assert_allclose(command['com_position'],origin+[.012,0.,-.01])
        np.testing.assert_allclose(command['com_velocity'],0.)
        self.assertTrue(tasks.hold_ready)

    def test_measured_plan_start_uses_estimator_after_balance_and_freezes_hold(self):
        tasks,est=self.make();tasks.config.measured_plan_start=True
        tasks.update(est,{},0.)
        est['com_position']=est['com_position']+np.array([.006,0.,-.002])
        tasks.prepare(est)
        np.testing.assert_allclose(tasks.plan.com0,tasks.baseplan['com_position']-tasks.reference_origin)
        np.testing.assert_allclose(tasks.baseplan['com_position'],est['com_position'])

    def test_lift_wait_regulation_cannot_authorize_an_unready_swing(self):
        tasks,est=self.make();tasks.config.lift_wait_controller='dcm';tasks.prepare(est)
        tasks.plan_clock=tasks.plan.ends[0]-.001
        est['com_position'][:2]=[.02,.03];est['com_velocity']=np.zeros(3)
        command=tasks.update(est,{},2.,active=True)
        self.assertEqual(command['phase'][0],0.)
        self.assertNotIn(0,tasks.gate_passed)
        self.assertIsNotNone(tasks.last_lift_wait)
        np.testing.assert_allclose(command['com_position'][:2],est['com_position'][:2])
        np.testing.assert_allclose(command['left_foot_position'],tasks.plan.feet0[1]+tasks.reference_origin)
        for i in range(180):tasks.update(est,{},2.002+i*.002,active=True)
        self.assertTrue(tasks.gate_fault)
        self.assertNotIn(0,tasks.gate_passed)


    def test_strict_touchdown_does_not_authorize_unready_second_lift(self):
        from native_crossing_tasks import continuous_sample
        tasks,est=self.make();tasks.config.middle=0.;tasks.config.strict_coincident_transfer=True
        tasks.config.capture=0.;tasks.config.dcm_landing=False;tasks.prepare(est)
        boundary=float(tasks.plan.ends[1]);tasks.plan_clock=boundary-.001;tasks.gate_passed={0}
        check=continuous_sample(tasks.plan,boundary-1e-8)
        target=check[1][:2]+check[2][:2]/tasks.plan.omega+tasks.reference_origin[:2]
        est['foot_contacts']=np.ones(4);est['left_ankle_position']=check[4][1]+tasks.reference_origin
        est['com_velocity']=np.zeros(3);est['com_position'][:2]=target+[0.,-.04]
        command=tasks.update(est,{},3.5,active=True)
        self.assertIn(1,tasks.gate_passed);self.assertNotIn(2,tasks.gate_passed)
        self.assertEqual(command['phase'][0],0.)
        command=tasks.update(est,{},3.502,active=True)
        self.assertNotIn(2,tasks.gate_passed);self.assertEqual(command['phase'][0],0.)
        self.assertIsNotNone(tasks.last_lift_wait)
        est['com_position'][:2]=target
        command=tasks.update(est,{},3.504,active=True)
        self.assertIn(2,tasks.gate_passed);self.assertEqual(command['phase'][0],2.)
        self.assertFalse(tasks.gate_fault)


if __name__=='__main__':unittest.main()
