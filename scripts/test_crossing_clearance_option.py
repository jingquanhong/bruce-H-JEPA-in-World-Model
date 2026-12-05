"""Check independent option semantics without starting a simulator."""
import copy
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent / 'data/bruce'))
from crossing_clearance_option import CrossingClearanceTasks
from native_dcm_landing import DCMLanding


def test_cross_clearance_does_not_change_prefix_or_bypass():
    tasks = CrossingClearanceTasks.__new__(CrossingClearanceTasks)
    tasks.config = SimpleNamespace(clearance=.06, height=.04, support_gate=True)
    tasks.plan = SimpleNamespace(height=.06, ends=[1.], marker=np.array([1., 2.]))
    tasks.plan_clock = .9
    tasks.bypass_admissible = True
    tasks.landing = DCMLanding.__new__(DCMLanding)
    tasks.landing.lateral_limits = [-.05, .05]
    tasks.landing.early_lateral = .02
    tasks.strategy_events = []
    original = copy.deepcopy(tasks)
    cross = tasks.strategy_candidate('cross')
    bypass = tasks.strategy_candidate('bypass')
    assert cross.plan.height == .06 and cross.config.clearance == .02
    assert bypass.plan.height == .06 and bypass.config.clearance == .06
    assert tasks.config.clearance == original.config.clearance
    assert cross.plan_clock == bypass.plan_clock == tasks.plan_clock
    assert cross.config.support_gate and bypass.config.support_gate
    np.testing.assert_array_equal(cross.plan.marker, tasks.plan.marker)
    assert hasattr(bypass.landing, 'lateral_limits')
    assert not hasattr(cross.landing, 'lateral_limits')
    tasks.commit_strategy(cross, 'cross', 2.9)
    assert tasks.config.clearance == .02 and tasks.plan.height == .06
    assert tasks.config.support_gate


if __name__ == '__main__':
    test_cross_clearance_does_not_change_prefix_or_bypass()
    print('crossing option invariants passed')
