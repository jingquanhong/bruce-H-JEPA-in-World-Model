import unittest
from types import SimpleNamespace
import numpy as np
from terminal_contact_recovery import ContactRecoveryMixin


class BaseTasks:
    def update(self,*args,**kwargs):
        return dict(phase=np.zeros(1),com_position=np.array([.2,0.,.35]),com_velocity=np.zeros(3),
            left_foot_position=np.array([.2,.08,.024]))


class FakeRecovery(ContactRecoveryMixin,BaseTasks):pass


class ContactRecoveryChecks(unittest.TestCase):
    def make(self):
        task=FakeRecovery();task.config=SimpleNamespace(terminal_contact_crouch=True)
        task.plan=SimpleNamespace(ends=[1.,1.5,1.5,2.]);task.plan_clock=2.1;task.strategy_events=[]
        return task

    def test_loaded_feet_do_not_crouch(self):
        t=self.make();cmd=t.update(dict(foot_contacts=np.ones(4)),{},4.)
        self.assertEqual(cmd['com_position'][2],.35)

    def test_unloaded_recovery_is_bounded_and_recovery_has_no_height_jump(self):
        t=self.make();est=dict(foot_contacts=np.array([1.,1.,0.,0.]))
        previous=.35
        for i in range(500):
            cmd=t.update(est,{},4.+i*.002)
            self.assertLessEqual(abs(cmd['com_position'][2]-previous),.00012001)
            self.assertGreaterEqual(cmd['com_position'][2],.325-1e-10)
            np.testing.assert_array_equal(cmd['left_foot_position'],[.2,.08,.024])
            previous=cmd['com_position'][2]
        cmd=t.update(dict(foot_contacts=np.ones(4)),{},5.)
        self.assertLessEqual(abs(cmd['com_position'][2]-previous),.00002001)
        np.testing.assert_array_equal(est['foot_contacts'],[1.,1.,0.,0.])

    def test_contact_press_only_moves_unloaded_foot_and_never_changes_com(self):
        t=self.make();t.config.terminal_contact_crouch=False;t.config.terminal_unloaded_press_m=.003
        for i in range(500):cmd=t.update(dict(foot_contacts=np.array([1.,1.,0.,0.])),{},4.+i*.002)
        self.assertAlmostEqual(cmd['left_foot_position'][2],.021)
        self.assertEqual(cmd['com_position'][2],.35)
        loaded=t.update(dict(foot_contacts=np.ones(4)),{},5.)
        np.testing.assert_array_equal(loaded['left_foot_position'],[.2,.08,.024])


if __name__=='__main__':unittest.main()
