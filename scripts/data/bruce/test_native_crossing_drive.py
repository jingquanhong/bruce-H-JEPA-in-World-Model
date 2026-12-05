import unittest
import numpy as np
from native_crossing_drive import blend_force_drives,NativeDriveBridge
from bruce_hardware_frames import NATIVE_DH_TO_BEAR as D,NATIVE_BEAR_TO_DH as B,MOTOR_TO_DH_OFFSET as O
from motor_balance_handoff import total_torque


class DriveChecks(unittest.TestCase):
    def test_transition_preserves_total_torque_and_position_continuity(self):
        q=np.r_[1.57,np.zeros(4),1.57,np.zeros(4)];v=np.linspace(-.1,.1,10)
        before=np.r_[np.ones(10),q+.02,np.zeros(10)]
        after=np.r_[np.ones(10)*2,q+.03,np.ones(10)*.1]
        for weight in (0.,.2,.7,1.):
            result=blend_force_drives(before,after,q,v,weight)
            np.testing.assert_allclose(total_torque(result,q,v),
                (1-weight)*total_torque(before,q,v)+weight*total_torque(after,q,v),atol=1e-14)
            np.testing.assert_allclose(result[10:],(1-weight)*before[10:]+weight*after[10:])

    def test_dh_bridge_preserves_raw_motor_command_after_handoff(self):
        q=np.r_[1.57,np.zeros(4),1.57,np.zeros(4)];v=np.zeros(10)
        raw=np.r_[np.linspace(-1,1,10),q+.01,np.ones(10)*.02]
        data=dict(goal_torques=D.T@raw[:10],goal_positions=B@raw[10:20]+O,goal_velocities=B@raw[20:])
        leg=dict(joint_positions=B@q+O,joint_velocities=B@v,voltage=np.array([16.]))
        bridge=NativeDriveBridge();bridge.start=-1.
        out,drive,_=bridge.command(data,leg,0.)
        np.testing.assert_allclose(drive,raw,atol=1e-14)
        for key in data:np.testing.assert_allclose(out[key],data[key],atol=1e-14)
        invalid=dict(data,goal_positions=data['goal_positions'].copy());invalid['goal_positions'][3]=5.
        with self.assertRaises(RuntimeError):bridge.command(invalid,leg,.002)


if __name__=='__main__':unittest.main()
