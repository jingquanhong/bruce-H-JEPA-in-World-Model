"""Physical-coordinate and cloning invariants for the serializable planner."""
import copy,json,unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from pure_dcm_detour_tasks import PureDCMDetourTasks
ROOT=Path(__file__).resolve().parents[3];T=ROOT/'output/bruce_hjepa_thesis_20261204'


class PureDCMChecks(unittest.TestCase):
    def make(self):
        cfg=SimpleNamespace(**json.loads((T/'pure_dcm_detour_arguments.json').read_text()))
        fixture=json.loads((ROOT/'output/bruce_5cm_deployment_20261127/restored_native_balance/complete_fixture.json').read_text())
        est={k:np.asarray(v,dtype=float) for k,v in fixture['ESTIMATOR_STATE'].items()}
        task=PureDCMDetourTasks(cfg,fixture['PLANNER_COMMAND']);task.hold_ready=True;task.prepare(est)
        return task,est

    def test_ground_support_is_not_replaced_by_moving_ankle_center(self):
        task,est=self.make();support,offset,target=task.nominal(est)
        rolled=copy.deepcopy(est)
        for side in ('right','left'):rolled[side+'_ankle_position'][1]-=.006
        support2,offset2,target2=task.nominal(rolled)
        np.testing.assert_allclose(support2,support,atol=1e-12)
        np.testing.assert_allclose(offset2,offset,atol=1e-12)
        np.testing.assert_allclose(target2,target,atol=1e-12)

    def test_hypothetical_update_leaves_actual_task_state_unchanged(self):
        task,est=self.make();task.start_clock=2.;task.begin_swing(est,3.)
        clone=copy.deepcopy(task);command=clone.update(est,{},3.1,active=True)
        self.assertIsNone(task.segments);self.assertIsNotNone(clone.segments)
        self.assertEqual(task.state_clock,3.);self.assertEqual(task.steps,0)
        self.assertTrue(all(np.isfinite(v).all() for v in command.values()))
        self.assertEqual(command['phase'][0],1.)
        self.assertEqual(clone.config.out,task.config.out)
        # There is no planner log file writer inside update: imagined clones
        # cannot overwrite live records or advance any physics engine.
        json.dumps(clone.strategy_events)

    def test_diagonal_preparation_uses_only_measured_state_and_clones(self):
        from diagonal_detour_tasks import DiagonalDetourTasks
        task,est=self.make();cfg=copy.copy(task.config);cfg.diagonal_preparation_y_m=.035
        diagonal=DiagonalDetourTasks(cfg,task.baseplan);diagonal.prepare(est)
        self.assertIsNone(diagonal.plan)
        diagonal.update(est,{},2.)
        clone=copy.deepcopy(diagonal);command=clone.update(est,{},2.4)
        self.assertGreater(command['com_position'][1],est['com_position'][1])
        self.assertFalse(diagonal.lateral_prepared)
        self.assertTrue(all(np.isfinite(v).all() for v in command.values()))


if __name__=='__main__':unittest.main()
