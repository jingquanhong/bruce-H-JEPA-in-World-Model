"""Hardware-independent standard-library tests of geometry and audit helpers."""
import unittest
from contact_geometry_gate import contact_plane_screen
from audit_landing_snapshot import evaluate


class ContactPlaneTests(unittest.TestCase):
    def test_heel_first_rejects_four_contact(self):
        x = contact_plane_screen([0.0011,-0.00007,0.00112,-0.000069],range(4))
        self.assertFalse(x['compatible_with_first_touch_plane'])
        self.assertGreater(x['selected_height_spread_m'],.001)

    def test_heel_pair_is_near_plane(self):
        x = contact_plane_screen([0.0011,-0.00007,0.00112,-0.000069],[1,3])
        self.assertTrue(x['compatible_with_first_touch_plane'])

    def test_inconsistent_pair_rejects(self):
        x = contact_plane_screen([0.,.0005,.0006,.0007],[0,1])
        self.assertFalse(x['compatible_with_first_touch_plane'])

    def test_rejects_bad_inputs(self):
        for hs,ids in [([0,0,0,float('nan')],[0]),([0,0,0,0],[]),([0,0,0,0],[4])]:
            with self.assertRaises(ValueError):
                contact_plane_screen(hs,ids)

    def test_audit_fails_closed_even_when_qp_solved(self):
        flight={'cases':[{'samples':[{'foot_heights_m':[.0011,-.00007,.0011,-.00007]}]}]}
        impact={'cases':[{'impact_contact_assumption':'four_points','solver_status':'solved',
                          'postimpact_model_velocity':[0,0,0,0,3,0]}]}
        recovery={'cases':[{'rows':[{'body_tilt_deg':4.8,'time_s':0},{'body_tilt_deg':8.1,'time_s':.02}],
                            'model_stable_for_100ms':False,'failure':{'reason':'tilt'}}]}
        r=evaluate(flight,impact,recovery)
        self.assertEqual(r['status'],'NOT_READY_FOR_HARDWARE')
        self.assertFalse(r['four_point_first_touch_screen']['compatible_with_first_touch_plane'])
        self.assertEqual(len(r['issues']),3)


if __name__=='__main__':
    unittest.main()
