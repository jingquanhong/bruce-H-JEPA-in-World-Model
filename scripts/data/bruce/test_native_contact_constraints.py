import unittest
import numpy as np
from native_contact_constraints import stance_contacts,mask_contact_force_bounds,wrap_native_contact_tasks


class NativeContactChecks(unittest.TestCase):
    def test_absent_point_has_zero_normal_limit_and_present_limits_are_preserved(self):
        l=np.full(26,-100.);u=np.zeros(26)
        for row in (10,15,20,25):l[row]=1.;u[row]=100.
        actual=stance_contacts([1,1,0,1],True,True)
        lo,hi=mask_contact_force_bounds(l,u,actual)
        self.assertEqual(lo[20],0.);self.assertEqual(hi[20],0.)
        np.testing.assert_array_equal(lo[[10,15,25]],1.)
        np.testing.assert_array_equal(hi[[10,15,25]],100.)
        full=mask_contact_force_bounds(l,u,np.ones(4,dtype=bool))
        np.testing.assert_array_equal(full[0],l);np.testing.assert_array_equal(full[1],u)

    def test_cost_drops_only_absent_contact_rows_and_constraints_share_snapshot(self):
        observed=np.array([1.,1.,0.,1.]);captured=[]
        def cost_update(Jac3,dJac3dq,w3,Jac6,dJac6dq,w6):
            captured.append((Jac3.copy(),Jac6.copy(),dJac6dq.copy()));return None,None
        def constraint_update():return np.zeros((26,28)),np.ones(26),np.full(26,100.)
        cost,con=wrap_native_contact_tasks(cost_update,constraint_update,lambda:observed)
        cost(np.ones((6,16)),np.ones(6),1000.,np.ones((6,16)),np.ones(6),1000.)
        observed[:]=1.
        A,l,u=con()
        np.testing.assert_array_equal(captured[0][0],1.)
        np.testing.assert_array_equal(captured[0][1][:3],0.)
        np.testing.assert_array_equal(captured[0][1][3:],1.)
        self.assertEqual(u[20],0.)

    def test_swing_foot_contact_cannot_override_phase_force_mask(self):
        np.testing.assert_array_equal(stance_contacts([1,1,1,1],True,False),[1,1,0,0])
        with self.assertRaises(ValueError):stance_contacts([1,1,.5,1],True,True)

    def test_unloaded_foot_keeps_position_task_without_airborne_support_force(self):
        captured={};observed=np.array([1.,1.,0.,0.])
        def cost_update(Jac3,dJac3dq,w3,Jac6,dJac6dq,w6,w4,Kp4,Kd4,w7,Kp7,Kd7,w5,Kp5,Kd5,w8,Kp8,Kd8):
            captured.update(w4=w4,w7=w7,Kp7=Kp7);return None,None
        def constraints():return np.zeros((26,28)),np.ones(26),np.full(26,100.)
        cost,con=wrap_native_contact_tasks(cost_update,constraints,lambda:observed,restore_unloaded=True)
        values=(np.ones((6,16)),np.zeros(6),1000.,np.ones((6,16)),np.zeros(6),1000.,
                1e-4,np.zeros((3,3)),np.zeros((3,3)),1e-4,np.zeros((3,3)),np.zeros((3,3)),
                1e-4,np.zeros((3,3)),np.zeros((3,3)),1e-4,np.zeros((3,3)),np.zeros((3,3)))
        cost(*values);_,lo,hi=con()
        self.assertEqual(captured['w4'],1e-4);self.assertEqual(captured['w7'],100.)
        np.testing.assert_array_equal(np.diag(captured['Kp7']),[500.,500.,100.])
        np.testing.assert_array_equal(hi[[20,25]],0.)
        observed[:]=1.;cost(*values)
        self.assertEqual(captured['w7'],1e-4)

    def test_foot_flattening_keeps_yaw_and_damping_without_changing_swing_task(self):
        from scipy.spatial.transform import Rotation
        captured={}
        def cost_update(Jac3,dJac3dq,w3,Jac6,dJac6dq,w6,
                        Jac5,dJac5dq,w5,Rr,Rrd,wrd,Jac8,dJac8dq,w8,Rl,Rld,wld):
            captured.update(Rrd=Rrd,wrd=wrd,Jac5=Jac5,Rld=Rld,w8=w8)
            return None,None
        def constraint_update():return np.zeros((26,28)),np.ones(26),np.full(26,100.)
        cost,_=wrap_native_contact_tasks(cost_update,constraint_update,lambda:[1,0,0,0],.01)
        rotation=Rotation.from_euler('zyx',[.7,.1,0.]).as_matrix()
        J=np.arange(32.).reshape(2,16);target=np.eye(3)
        cost(np.ones((6,16)),np.zeros(6),1000.,np.ones((6,16)),np.zeros(6),1e-4,
             J,np.ones(2),1e-4,rotation,target,np.ones(3),J,np.ones(2),1.,rotation,target,np.ones(3))
        yaw=np.arctan2(rotation[1,0],rotation[0,0])
        np.testing.assert_allclose(captured['Rrd'],Rotation.from_euler('z',yaw).as_matrix(),atol=1e-12)
        np.testing.assert_array_equal(captured['wrd'],0.)
        np.testing.assert_array_equal(captured['Jac5'],J)
        np.testing.assert_array_equal(captured['Rld'],target)
        self.assertEqual(captured['w8'],1.)


if __name__=='__main__':unittest.main()
