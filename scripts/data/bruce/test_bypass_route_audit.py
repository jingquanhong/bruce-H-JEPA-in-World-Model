import unittest
import numpy as np
from bypass_route_audit import BypassRouteAudit


class BypassAuditChecks(unittest.TestCase):
    def test_stepping_above_obstacle_is_not_a_bypass(self):
        audit=BypassRouteAudit(dict(parts=[dict(kind='box',position=[.1,0.,.02],size=[.05,.08,.04])]))
        audit.observe([[.08,-.02,.10],[.08,.07,0.]],[[.14,.02,.12],[.14,.10,.02]])
        self.assertFalse(audit.report()['horizontal_detour_verified'])
        self.assertEqual(audit.report()['foot_horizontal_overlap_samples'],[1,0])

    def test_soles_outside_obstacle_side_are_a_detour(self):
        audit=BypassRouteAudit(dict(parts=[dict(kind='box',position=[.1,-.12,.02],size=[.05,.08,.04])]))
        audit.observe([[.08,-.06,0.],[.08,.06,0.]],[[.14,-.04,.02],[.14,.08,.02]])
        self.assertTrue(audit.report()['horizontal_detour_verified'])


if __name__=='__main__':unittest.main()
