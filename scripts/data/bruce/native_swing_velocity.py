"""Consistent derivative of five-DOF swing position/direction IK, no robot I/O."""
import numpy as np


def consistent_swing_velocity(kin,q_goal,side,body_rotation,body_velocity,body_gyro,
                              foot_velocity,foot_rotation,foot_ang_rate,damped=False):
    q_goal=np.asarray(q_goal,dtype=float)
    fk=kin.legFK(*q_goal,*np.zeros(10));off=17*side
    position=fk[off+8];rotation=fk[off+14]
    jacobian=np.vstack((fk[off+10],(rotation.T@fk[off+15])[1:3]))
    linear=body_rotation.T@(np.asarray(foot_velocity)-np.asarray(body_velocity))-np.cross(body_gyro,position)
    angular=rotation.T@(body_rotation.T@foot_rotation@foot_ang_rate-body_gyro)
    rhs=np.r_[linear,angular[1:3]]
    if damped:
        # Recovery near extension uses a bounded damped inverse, while the
        # actual actuator angle/speed/torque guards remain fully active.
        u,s,vh=np.linalg.svd(jacobian,full_matrices=False)
        damping=max(.002,.02*(1-min(float(s.min())/.02,1.)))
        velocity=vh.T@((s/(s*s+damping*damping))*(u.T@rhs))
        from bruce_hardware_frames import NATIVE_DH_TO_BEAR
        mapping=NATIVE_DH_TO_BEAR[side*5:side*5+5,side*5:side*5+5]
        peak=float(np.max(abs(mapping@velocity)))
        if peak>6.:velocity*=6./peak
    else:
        if np.linalg.cond(jacobian)>1e5:raise RuntimeError('Swing IK derivative near singularity')
        velocity=np.linalg.solve(jacobian,rhs)
    if not np.isfinite(velocity).all():raise RuntimeError('Nonfinite swing IK velocity')
    return velocity


def correct_native_swing_command(kin,command,estimate,plan):
    """Same kinematic correction for private simulation and the native writer."""
    phase=int(np.asarray(plan['phase'])[0])
    if phase not in (1,2):return command
    side=1 if phase==1 else 0;label=('right','left')[side]
    result=dict(command);velocity=np.array(command['goal_velocities'],copy=True)
    velocity[side*5:side*5+5]=consistent_swing_velocity(kin,command['goal_positions'],side,
        estimate['body_rot_matrix'],estimate['body_velocity'],estimate['body_ang_rate'],
        plan[label+'_foot_velocity'],plan[label+'_foot_rot_matrix'],plan[label+'_foot_ang_rate'])
    result['goal_velocities']=velocity
    return result


def condition_native_command(kin,command,estimate,plan,*,consistent_swing=False,stance_yaw_zero_ff=False):
    result=correct_native_swing_command(kin,command,estimate,plan) if consistent_swing else command
    if stance_yaw_zero_ff:
        phase=int(np.asarray(plan['phase'])[0])
        if phase not in (0,1,2):raise ValueError('Invalid stance phase')
        stance=[0,5] if phase==0 else [0] if phase==1 else [5]
        if np.max(abs(np.asarray(result['goal_velocities'])[stance]))>1e-8:
            raise RuntimeError('Stance yaw feedforward mask requires the fixed-yaw position hold')
        result=dict(result);torque=np.array(result['goal_torques'],copy=True);torque[stance]=0.
        result['goal_torques']=torque
    return result
