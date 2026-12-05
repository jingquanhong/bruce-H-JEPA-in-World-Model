import unittest
import numpy as np
from landing_forecast_risk import observed_forecast,risk


class LandingForecastChecks(unittest.TestCase):
    def setUp(self):
        self.artifact={'stats':{'proprio':{'mean':np.zeros(35),'std':np.ones(35)}}}
        w=np.zeros((100,35));w[-36:-1]=np.eye(35)
        self.decoder=dict(xmean=np.zeros(99),xstd=np.ones(99),ymean=np.zeros(35),ystd=np.ones(35),weights=w)

    def test_hierarchical_times_cover_trained_ranges_without_duplication(self):
        predictions={i:np.full((1,12,99),i,dtype=float) for i in (1,2,3)}
        state,t=observed_forecast(predictions,self.artifact,{2:self.decoder,3:self.decoder},48)
        self.assertEqual(state.shape,(1,24,35))
        self.assertAlmostEqual(t[11],.24);self.assertAlmostEqual(t[12],.28)
        self.assertAlmostEqual(t[17],.48);self.assertAlmostEqual(t[18],.56);self.assertAlmostEqual(t[-1],.96)
        np.testing.assert_array_equal(state[0,:,0],[1]*12+[2]*6+[3]*6)

    def test_long_hierarchy_cannot_invent_missing_state_decoder(self):
        with self.assertRaisesRegex(ValueError,'readouts'):
            observed_forecast({1:np.zeros((1,12,99))},self.artifact,None,48)

    def test_flat_has_actual_fine_predictions_through_same_end_time(self):
        state,t=observed_forecast({1:np.zeros((2,48,99))},self.artifact,None,48)
        self.assertEqual(state.shape,(2,48,35));self.assertAlmostEqual(t[-1],.96)

    def test_invalid_orientation_is_rejected_before_risk_scoring(self):
        with self.assertRaisesRegex(ValueError,'quaternion'):
            risk(np.zeros((1,35)),np.array([.02]),None,0.,None,dict(height=.04,near=.08,depth=.05))


if __name__=='__main__':unittest.main()
