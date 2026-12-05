"""Protect causal temporal alignment and paired-history validity in reporting."""
import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from bruce_late_forecast_report import physical_targets,paired_prefix


class ForecastAuditChecks(unittest.TestCase):
    def test_next_state_targets_start_at_current_block_end(self):
        q=np.zeros((5,17));q[:,3]=1.;q[:,0]=np.arange(1,6)*.02
        bounds=np.zeros((5,2,2,3));bounds[:,:,:,0]=q[:,0,None,None]
        result=physical_targets(dict(next_qpos=q,foot_bounds=bounds),2,2)
        np.testing.assert_allclose(result[:,0],[.06,.08])
        np.testing.assert_allclose(result[:,2:6],np.array([[.06]*4,[.08]*4]))

    def test_early_termination_is_not_padded(self):
        q=np.zeros((4,17));q[:,3]=1.;bounds=np.zeros((4,2,2,3))
        self.assertEqual(physical_targets(dict(next_qpos=q,foot_bounds=bounds),3,48).shape,(1,8))

    def test_equal_images_do_not_hide_different_control_prefix(self):
        keys=('state','truth_robot_state','tasks','motor_request','controller_proprio')
        a={k:np.zeros((20,2)) for k in keys};c={k:v.copy() for k,v in a.items()}
        inputs=[{k:np.zeros((2,3)) for k in ('pixels','proprio','past_actions')} for _ in range(2)]
        self.assertTrue(all(paired_prefix(a,c,2,inputs).values()))
        c['motor_request'][12,0]=.01
        with self.assertRaisesRegex(ValueError,'histories differ'):paired_prefix(a,c,2,inputs)


if __name__=='__main__':unittest.main()
