import unittest
from types import SimpleNamespace
from nominal_phase_imagination import nominal_phase_clone


class NominalPhaseGuardChecks(unittest.TestCase):
    def test_only_independent_hypothetical_config_changes(self):
        actual=SimpleNamespace(config=SimpleNamespace(support_gate=True,thresholds=[.015,.35]),plan_clock=.9,gates=[[1,0,1]])
        future=nominal_phase_clone(actual)
        self.assertTrue(actual.config.support_gate);self.assertFalse(future.config.support_gate)
        future.config.thresholds[0]=99;future.gates.append([2,1,0]);future.plan_clock=2.
        self.assertEqual(actual.config.thresholds,[.015,.35]);self.assertEqual(actual.gates,[[1,0,1]]);self.assertEqual(actual.plan_clock,.9)


if __name__=='__main__':unittest.main()
