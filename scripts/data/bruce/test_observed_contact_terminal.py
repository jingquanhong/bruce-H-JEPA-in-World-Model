import unittest
import numpy as np
from observed_contact_terminal import ObservedContactTerminal, project_support, support_hull


class ContactTerminalChecks(unittest.TestCase):
    def state(self):
        state = dict(com_position=np.array([0., 0., .35]), com_velocity=np.zeros(3),
                     foot_contacts=np.ones(4))
        for side, y in [('right', -.065), ('left', .065)]:
            state[f'{side}_toe_position'] = np.array([.055, y, 0.])
            state[f'{side}_heel_position'] = np.array([-.038, y, 0.])
            state[f'{side}_ankle_position'] = np.array([0., y, .025])
        return state

    def test_single_heel_and_line_support_never_use_an_absent_contact(self):
        s = self.state(); t = ObservedContactTerminal(5., .35)
        s['foot_contacts'] = np.array([0., 1., 0., 0.])
        t.sample(0., s, np.zeros(3))
        np.testing.assert_allclose(t.diagnostics[-1][15:17], [-.038, -.065])
        s['left_toe_position'] += [100., 100., 0.]
        t.sample(.002, s, np.zeros(3))
        np.testing.assert_allclose(t.diagnostics[-1][15:17], [-.038, -.065])
        hull = support_hull([[-.038, -.065], [.055, -.065]])
        np.testing.assert_allclose(project_support([0., 1.], hull), [0., -.065])

    def test_interior_lip_dcm_moves_towards_center(self):
        s = self.state(); s['com_velocity'][0] = .05
        t = ObservedContactTerminal(5., .35)
        _, _, a = t.sample(0., s, np.zeros(3))
        xi = s['com_position'][:2]+s['com_velocity'][:2]/5.
        xi_dot = s['com_velocity'][:2]+a[:2]/5.
        self.assertLess(float((xi-[.02, 0.])@xi_dot), 0.)

    def test_translation_equivariance_and_no_input_mutation(self):
        s = self.state(); saved = {k: v.copy() for k, v in s.items()}
        first = ObservedContactTerminal(5., .35).sample(0., s, np.zeros(3))
        origin = np.array([.3, -.2, .1])
        moved = {k: (v+origin if k.endswith('_position') else v.copy()) for k, v in s.items()}
        second = ObservedContactTerminal(5., .35).sample(0., moved, origin)
        for a, b in zip(first, second): np.testing.assert_allclose(a, b, atol=1e-12)
        for k, v in saved.items(): np.testing.assert_array_equal(s[k], v)

    def test_no_contact_is_not_invented_and_missing_geometry_fails(self):
        s = self.state(); s['foot_contacts'][:] = 0.
        t = ObservedContactTerminal(5., .35); t.sample(0., s, np.zeros(3))
        self.assertTrue(np.isnan(t.diagnostics[-1][15:17]).all())
        del s['right_heel_position']
        with self.assertRaises(KeyError): t.sample(.002, s, np.zeros(3))


if __name__ == '__main__': unittest.main()
