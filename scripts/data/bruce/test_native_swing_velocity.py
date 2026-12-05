import unittest,sys,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from native_swing_velocity import consistent_swing_velocity,correct_native_swing_command,condition_native_command


class SwingVelocityChecks(unittest.TestCase):
    def test_stance_feedforward_cannot_cancel_the_fixed_yaw_servo(self):
        data=dict(goal_positions=np.zeros(10),goal_velocities=np.zeros(10),goal_torques=np.arange(1.,11.))
        for phase,indices in [(0,[0,5]),(1,[0]),(2,[5])]:
            out=condition_native_command(None,data,{},dict(phase=np.array([phase])),stance_yaw_zero_ff=True)
            expected=data['goal_torques'].copy();expected[indices]=0.
            np.testing.assert_array_equal(out['goal_torques'],expected)
            np.testing.assert_array_equal(out['goal_positions'],data['goal_positions'])
        np.testing.assert_array_equal(data['goal_torques'],np.arange(1.,11.))
        data['goal_velocities'][0]=.1
        with self.assertRaises(RuntimeError):condition_native_command(None,data,{},dict(phase=np.zeros(1)),stance_yaw_zero_ff=True)

    def test_velocity_matches_position_and_foot_direction_derivatives(self):
        from native_wbc_private import load_source_models
        root=Path(__file__).resolve().parents[3];repo=root/'output/bruce_5cm_deployment_20261127/native_reference_test'
        sys.path.insert(0,str(repo));load_source_models(repo)
        import Library.ROBOT_MODEL.BRUCE_kinematics as kin
        initial=json.loads((root/'output/bruce_repair_20261129/integrated_native_v2/initialization.json').read_text())['native_joint_positions']
        for side in (0,1):
            q=np.array(initial);q[side*5+3]-=.2;q[side*5+4]+=.1
            fk=kin.legFK(*q,*np.zeros(10));off=17*side
            R=Rotation.from_euler('xyz',[.02,-.03,.01]).as_matrix()
            gyro=np.array([.01,.02,-.03]);base_v=np.array([.02,-.01,0.]);target_v=np.array([.15,.02,.08])
            foot_R=R@fk[off+14];rate=np.zeros(3)
            dq=consistent_swing_velocity(kin,q,side,R,base_v,gyro,target_v,foot_R,rate)
            eps=1e-7;next_q=q.copy();next_q[side*5:side*5+5]+=dq*eps
            nxt=kin.legFK(*next_q,*np.zeros(10))
            actual_v=base_v+R@(np.cross(gyro,fk[off+8])+(nxt[off+8]-fk[off+8])/eps)
            np.testing.assert_allclose(actual_v,target_v,atol=1e-6)
            omega=R@gyro+R@Rotation.from_matrix(nxt[off+14]@fk[off+14].T).as_rotvec()/eps
            np.testing.assert_allclose((foot_R.T@omega)[1:3],0.,atol=1e-6)
            command=dict(goal_positions=q,goal_velocities=np.zeros(10),goal_torques=np.ones(10))
            estimate=dict(body_rot_matrix=R,body_velocity=base_v,body_ang_rate=gyro)
            label=('right','left')[side]
            plan=dict(phase=np.array([2 if side==0 else 1]))
            plan.update({label+'_foot_velocity':target_v,label+'_foot_rot_matrix':foot_R,label+'_foot_ang_rate':rate})
            corrected=correct_native_swing_command(kin,command,estimate,plan)
            np.testing.assert_allclose(corrected['goal_velocities'][side*5:side*5+5],dq,atol=1e-12)
            np.testing.assert_array_equal(command['goal_velocities'],0.)
            np.testing.assert_array_equal(corrected['goal_torques'],1.)
            plan['phase'][:]=0
            self.assertIs(correct_native_swing_command(kin,command,estimate,plan),command)


if __name__=='__main__':unittest.main()
