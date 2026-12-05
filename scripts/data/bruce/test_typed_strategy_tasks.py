import json,unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from typed_strategy_tasks import TypedStrategyTasks
from diagonal_detour_tasks import DiagonalDetourTasks

ROOT=Path(__file__).resolve().parents[3]


class TypedTasksChecks(unittest.TestCase):
    def make(self):
        cfg=json.loads((ROOT/'output/bruce_hjepa_thesis_20261204/multistrategy_experts_v1/00_cross/result.json').read_text())['arguments']
        fixture=json.loads((ROOT/cfg['fixture']).read_text())
        cfg['sole_geometry']=str(ROOT/cfg['sole_geometry'])
        tasks=TypedStrategyTasks(SimpleNamespace(**cfg),fixture['PLANNER_COMMAND'])
        est={k:np.array(v,dtype=float) for k,v in fixture['ESTIMATOR_STATE'].items()}
        tasks.update(est,{},0.);tasks.update(est,{},1.);tasks.prepare(est)
        return tasks,est

    def test_unexecuted_choices_do_not_mutate_actual_state_machine(self):
        tasks,est=self.make();original=tasks.plan.feet2.copy()
        bypass=tasks.strategy_candidate('bypass')
        self.assertIsInstance(bypass,DiagonalDetourTasks)
        np.testing.assert_array_equal(tasks.plan.feet2,original)
        self.assertNotAlmostEqual(bypass.plan.height,tasks.plan.height)
        self.assertEqual(tasks.plan_clock,0.)

    def test_wide_obstacle_is_rejected_by_limited_bypass_not_silently_narrowed(self):
        tasks,est=self.make();tasks.strategy_launch_template.config.obstacle_y_max=.25
        with self.assertRaisesRegex(ValueError,'separate lateral gait'):tasks.strategy_candidate('bypass')
        self.assertIsNotNone(tasks.strategy_candidate('cross').plan)

    def test_late_switch_is_rejected(self):
        tasks,est=self.make();candidate=tasks.strategy_candidate('bypass')
        tasks.plan_clock=float(tasks.plan.ends[0])
        with self.assertRaisesRegex(ValueError,'midair'):tasks.commit_strategy(candidate,'bypass',3.)

    def test_shared_transfer_options_preserve_com_prefix_and_change_only_swing(self):
        from shared_transfer_strategy import SharedTransferTasks
        original,est=self.make()
        tasks=SharedTransferTasks(original.config,original.baseplan)
        tasks.update(est,{},0.);tasks.update(est,{},1.);tasks.prepare(est)
        tasks.plan_clock=tasks.plan.ends[0]-.1
        cross=tasks.strategy_candidate('cross');bypass=tasks.strategy_candidate('bypass')
        # sample() computes derivatives with a1ms finite-difference stencil;
        # keep that stencil before lift when checking the common prefix.
        for t in np.linspace(0,tasks.plan.ends[0]-.002,8):
            left=cross.plan.sample(t);right=bypass.plan.sample(t)
            for a,b in zip(left[1:7],right[1:7]):np.testing.assert_allclose(a,b)
        t=tasks.plan.ends[0]+.2
        left=cross.plan.sample(t);right=bypass.plan.sample(t)
        for a,b in zip(left[1:4],right[1:4]):np.testing.assert_array_equal(a,b)
        self.assertGreater(left[4][1,2],right[4][1,2])

    def test_shared_transfer_uses_crossing_for_observed_wide_beam(self):
        from shared_transfer_strategy import SharedTransferTasks
        original,est=self.make();original.config.obstacle_y_max=.25;original.config.wide_crossing_clearance=.02
        tasks=SharedTransferTasks(original.config,original.baseplan)
        tasks.update(est,{},0.);tasks.update(est,{},1.);tasks.prepare(est)
        self.assertEqual(tasks.default_strategy,'cross')
        self.assertFalse(tasks.bypass_admissible)
        with self.assertRaisesRegex(ValueError,'separate lateral gait'):tasks.strategy_candidate('bypass')
        self.assertAlmostEqual(tasks.strategy_candidate('cross').plan.height,tasks.config.height+.02)


if __name__=='__main__':unittest.main()
