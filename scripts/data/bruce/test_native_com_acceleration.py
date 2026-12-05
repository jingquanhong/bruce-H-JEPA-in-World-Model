import unittest
import numpy as np
from native_crossing_feedback import acceleration_com_velocity


class COMAccelerationChecks(unittest.TestCase):
    def test_native_feedback_is_not_counted_twice_across_support_modes(self):
        yaw=.18;R=np.array([[np.cos(yaw),-np.sin(yaw),0.],[np.sin(yaw),np.cos(yaw),0.],[0.,0.,1.]])
        position=np.array([.02,-.03,.37]);target=position+np.array([.001,-.002,0.])
        velocity=np.array([.01,-.008,0.]);vref=np.array([.012,-.005,0.]);acc=np.array([.03,-.02,0.])
        reference=[0,target,vref,acc]
        wanted=acc[:2]+50*(target-position)[:2]+14*(vref-velocity)[:2]
        for phase in (0,1,2):
            goal,_=acceleration_com_velocity(reference,position,velocity,phase,R)
            if phase==0:actual=50*(target-position)[:2]+10*(goal-velocity)[:2]
            else:
                f=R[:2,0];l=np.array([-f[1],f[0]]);moving=abs(f@goal[:2])>=.005
                actual=f*((2*np.clip(f@(target-position)[:2],-.05,.05) if moving else 0.)+(10 if moving else 5)*f@(goal-velocity)[:2])
                actual+=l*(5*l@(goal-velocity)[:2])
            np.testing.assert_allclose(actual,wanted,atol=1e-12)


if __name__=='__main__':unittest.main()
