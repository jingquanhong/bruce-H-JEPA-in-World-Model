"""Native DH force-mode bridge with a continuous initial torque transition."""
import numpy as np
from bruce_hardware_frames import NATIVE_DH_TO_BEAR as D,NATIVE_BEAR_TO_DH as B,MOTOR_TO_DH_OFFSET as O
from motor_balance_handoff import total_torque,smoothstep


def blend_force_drives(previous,following,q,v,weight):
    if not 0<=weight<=1:raise ValueError('Invalid transition weight')
    out=(1-weight)*np.asarray(previous)+weight*np.asarray(following)
    wanted=(1-weight)*total_torque(previous,q,v)+weight*total_torque(following,q,v)
    out[:10]=wanted-3.5*(out[10:20]-q)-.35*(out[20:]-v)
    return out


class NativeDriveBridge:
    def __init__(self,transition_s=.3):
        self.transition_s=transition_s;self.start=None;self.initial=None

    def command(self,data,leg,now,initial_motor_torque=None):
        q=D@(leg['joint_positions']-O);v=D@leg['joint_velocities']
        drive=np.r_[B.T@data['goal_torques'],D@(data['goal_positions']-O),D@data['goal_velocities']]
        if not np.isfinite(np.r_[drive,q,v,now]).all():raise ValueError('Nonfinite motor command/feedback')
        if self.start is None:
            if initial_motor_torque is None:raise ValueError('Measured initial motor current is required for handoff')
            self.initial=np.r_[np.asarray(initial_motor_torque),q,v];self.start=now
        if now-self.start<self.transition_s:
            drive=blend_force_drives(self.initial,drive,q,v,smoothstep(now-self.start,self.transition_s))
        raw_min=np.full(10,-3.);raw_max=np.full(10,3.);raw_min[[0,5]]=0.;raw_max[[0,5]]=np.pi
        if np.any(q<raw_min+.02) or np.any(q>raw_max-.02):raise RuntimeError('Measured raw motor angle limit')
        if np.any(drive[10:20]<raw_min+.02) or np.any(drive[10:20]>raw_max-.02):raise RuntimeError('Requested raw motor angle limit')
        if np.max(abs(v))>10 or np.max(abs(drive[20:]))>10:raise RuntimeError('Motor speed limit')
        if np.max(abs(drive[10:20]-q))>.35:raise RuntimeError('Motor position tracking/target jump exceeds .35 rad')
        voltage=float(leg['voltage'][0])
        if not 12<=voltage<=16.8:raise RuntimeError('Voltage outside modeled envelope')
        torque=total_torque(drive,q,v);speed0=27.3*voltage*2*np.pi/60
        envelope=np.where(torque*v>0,10.46*np.maximum(0,1-abs(v)/speed0),10.46)
        if np.any(abs(torque)>envelope):raise RuntimeError('Requested total motor torque exceeds speed/voltage envelope')
        out=dict(data,BEAR_mode=np.array([3.]),goal_positions=B@drive[10:20]+O,
            goal_velocities=B@drive[20:],goal_torques=D.T@drive[:10])
        return out,drive,torque
