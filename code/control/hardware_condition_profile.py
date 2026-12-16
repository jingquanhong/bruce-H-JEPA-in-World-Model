"""Simulation-only measured constraints plus explicitly identified assumptions.

No hardware imports. Saved compute durations are replayed when supplied;
legacy profiles fall back to quantile reconstruction. Commands arrive on
conservative 5ms simulation ticks. Neither measures actuator transport latency.
"""

from tools.project_paths import relocate as relocate_recorded_paths
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from bruce_hardware_frames import native_jacobian, NATIVE_DH_TO_BEAR


class HardwareConditions:
    def __init__(self,path,seed):
        self.config=relocate_recorded_paths(json.loads(Path(path).read_text()))
        self.rng=np.random.default_rng(seed+31000)
        self.filtered_velocity=None
        self.pending=[];self.last=np.zeros(10);self.accepted=-1;self.tick=0
        self.command_log=[]
        self.compute_replay=None
        if self.config.get('compute_replay_file'):
            values=np.load(self.config['compute_replay_file'])
            if values.ndim!=1 or not len(values) or not np.isfinite(values).all() or np.any(values<0):
                raise ValueError('Expected finite, nonnegative measured compute durations in ms')
            self.compute_replay=values
            self.compute_phase=int(self.rng.integers(len(values)))
        self.gyro_replay=None
        if self.config.get('gyro_replay_file'):
            rows=relocate_recorded_paths(json.loads(Path(self.config['gyro_replay_file']).read_text()))
            rows=[x for x in rows if x['seconds']>.2]
            times=np.array([x['seconds'] for x in rows]);times-=times[0]
            self.gyro_replay=(times,np.array([x['omega'] for x in rows]))
            self.gyro_replay_phase=self.rng.uniform(0,times[-1])

    def observe(self,state,velocity_lead=0.):
        s={k:np.array(v,copy=True) for k,v in state.items()}
        R=Rotation.from_quat(np.r_[s['base_quat'][1:],s['base_quat'][0]])
        gyro=R.inv().apply(s['base_ang'])
        if self.gyro_replay is None:
            gyro+=np.array(self.config['gyro_mean_rad_s'])+self.rng.normal(0,self.config['gyro_std_rad_s'])
        else:
            times,samples=self.gyro_replay
            t=(self.gyro_replay_phase+self.tick*.005)%times[-1]
            gyro+=np.array([np.interp(t,times,samples[:,k]) for k in range(3)])
        s['base_ang']=R.apply(gyro)
        if self.config.get('native_velocity_filter',True):
            vm=NATIVE_DH_TO_BEAR@native_jacobian(s['dof_pos'][6:16])
            velocity=vm@s['dof_vel'][6:16]
            if self.filtered_velocity is None:self.filtered_velocity=velocity.copy()
            # Native driver past weight .90 at 1000Hz, aggregated over 5ms.
            alpha=1-.9**5
            previous=self.filtered_velocity.copy()
            self.filtered_velocity+=alpha*(velocity-self.filtered_velocity)
            # Bounded lead of the native IIR, using observed filtered velocity
            # history only. No simulator true velocity is supplied to WBC.
            correction=(1-alpha)/alpha*(self.filtered_velocity-previous)
            estimate=self.filtered_velocity+velocity_lead*np.clip(correction,-1.,1.)
            s['dof_vel'][6:16]=np.linalg.solve(vm,estimate)
        return s

    def delayed_command(self,command):
        # Prefer raw measured duration replay; legacy profiles use quantiles.
        timing=self.config.get('compute_delay',True)
        if timing:
            if self.compute_replay is not None:
                value=self.compute_replay[(self.compute_phase+self.tick)%len(self.compute_replay)]
                duration=(value*self.config.get('compute_replay_scale',1.)+
                    self.config.get('actuation_transport_assumption_ms',0.))*.001
            else:
                u=self.rng.random()
                duration=np.interp(u,[0,.5,.95,649/672,.99,1],
                    [2.8,3.967488,4.827441,5.,5.331930,5.660589])*.001
            ticks=int(np.ceil(duration/.005))
        else:duration=0.;ticks=0
        self.pending.append((self.tick+ticks,self.tick,np.asarray(command).copy()))
        for ready,seq,value in self.pending:
            if ready<=self.tick and seq>self.accepted:
                self.last=value;self.accepted=seq
        self.pending=[x for x in self.pending if x[0]>self.tick]
        self.command_log.append([self.tick*.005,duration,ticks*.005,self.accepted])
        self.tick+=1
        return self.last.copy()


def predict_state(state,seconds):
    """Constant-velocity command-age prediction; uses observed feedback only."""
    if seconds==0:return state
    s={k:np.array(v,copy=True) for k,v in state.items()}
    s['base_pos']+=s['base_vel']*seconds
    s['dof_pos'][6:16]+=s['dof_vel'][6:16]*seconds
    R=Rotation.from_quat(np.r_[s['base_quat'][1:],s['base_quat'][0]])
    xyzw=(Rotation.from_rotvec(s['base_ang']*seconds)*R).as_quat()
    s['base_quat']=np.r_[xyzw[3],xyzw[:3]]
    return s
