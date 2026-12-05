"""Robot-I/O-free phase gates and bumpless force-mode transitions."""
import numpy as np

SERVO_KP=3.5
SERVO_KD=.35

def smoothstep(t,seconds):
    if not np.isfinite([t,seconds]).all() or seconds<=0:
        raise ValueError('Invalid transition time')
    x=np.clip(t/seconds,0.,1.)
    return float(10*x**3-15*x**4+6*x**5)

def total_torque(drive,q,v):
    drive=np.asarray(drive,dtype=float)
    if drive.shape!=(30,):raise ValueError('Expected thirty motor command values')
    return drive[:10]+SERVO_KP*(drive[10:20]-q)+SERVO_KD*(drive[20:]-v)

def measured_pose_equivalent(drive,q,v):
    """Same instantaneous total force-mode torque, with measured pose goals."""
    return np.r_[total_torque(drive,q,v),q,v]

def blend_total_torque(previous,following,q,v,weight):
    """Keep pose goals continuous while transferring total motor torque."""
    if not 0<=weight<=1:raise ValueError('Invalid handoff weight')
    out=np.asarray(previous,dtype=float).copy()
    wanted=(1-weight)*total_torque(previous,q,v)+weight*total_torque(following,q,v)
    out[:10]=wanted-SERVO_KP*(out[10:20]-q)-SERVO_KD*(out[20:]-v)
    return out

class StableBalanceGate:
    """A continuous stationary two-foot window, never just elapsed waiting."""
    def __init__(self,seconds=1.,tilt_deg=5.,omega_max=.25,joint_speed_max=.5):
        if not np.isfinite([seconds,tilt_deg,omega_max,joint_speed_max]).all() or min(seconds,tilt_deg,omega_max,joint_speed_max)<=0:
            raise ValueError('Invalid stability gate limits')
        self.seconds=seconds;self.tilt_deg=tilt_deg
        self.omega_max=omega_max;self.joint_speed_max=joint_speed_max
        self.since=None;self.previous=None

    def update(self,now,contacts,tilt_deg,omega,joint_v,controller_ready=True):
        values=np.r_[now,tilt_deg,omega,joint_v]
        if not np.isfinite(values).all() or (self.previous is not None and now<self.previous):
            raise ValueError('Invalid balance gate feedback/time')
        self.previous=now
        ready=bool(controller_ready and np.asarray(contacts,dtype=bool).all()
                   and abs(tilt_deg)<=self.tilt_deg and np.linalg.norm(omega)<=self.omega_max
                   and np.max(abs(np.asarray(joint_v)))<=self.joint_speed_max)
        self.since=(now if self.since is None else self.since) if ready else None
        return self.since is not None and now-self.since>=self.seconds
