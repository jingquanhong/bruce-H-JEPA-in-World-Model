"""Retimed joint hints; physical support and balance are checked online.

These IK hints are not a stand-alone feasible whole-body controller. In
particular, they do not certify flat support soles or dynamic stability.
"""
import numpy as np
import torch
from crossing_ik_prior import solve_joint_reference
from qualification import BEAR_TO_JOINT_RIGHT, BEAR_TO_JOINT_LEFT


def smooth(u):
    u=np.clip(u,0,1)
    return u**3*(10-15*u+6*u*u)


class GuidedCrossingReference:
    def __init__(self, env, samples=41, lift_clearance=.025, forward_margin=.06,
                 time_scale=1., com_shift=.0759):
        self.samples=samples
        self.transfer_fraction=.55
        row=env.row.copy()
        offset=env.nominal_com_offset.cpu().numpy()
        y=.0759;z=.025;far=env.center+env.thickness/2
        right,left=far+forward_margin,far+forward_margin+.015
        high=z+env.height+lift_clearance
        feet=np.array([[[0,-y,z],[0,y,z]],[[0,-y,high],[0,y,z]],
                       [[right,-y,high],[0,y,z]],[[right,-y,z],[0,y,z]],
                       [[right,-y,z],[0,y,high]],[[right,-y,z],[left,y,high]],
                       [[right,-y,z],[left,y,z]],[[right,-y,z],[left,y,z]]])
        com_z=row[2]+offset[2]
        com=np.array([[row[0]+offset[0],offset[1],com_z],[0,com_shift,com_z],
                      [0,com_shift,com_z],[0,com_shift,com_z],[right,-com_shift,com_z],
                      [right,-com_shift,com_z],[right,-com_shift,com_z],[(right+left)/2,0,com_z]])
        if env.lead_left:
            feet=feet[:,::-1].copy();feet[:,:,1]*=-1;com[:,1]*=-1
        base=com-offset
        jb=np.zeros((10,10));jb[:5,:5]=np.linalg.inv(BEAR_TO_JOINT_RIGHT);jb[5:,5:]=np.linalg.inv(BEAR_TO_JOINT_LEFT)
        qs,fs,bs,cs,times,errors=[],[],[],[],[],[]
        for phase in range(7):
            qrows,frows,brows,crows=[],[],[],[]
            for u in np.linspace(0,1,samples):
                a=smooth(u/self.transfer_fraction) if phase in (0,3) else smooth(u)
                b=smooth((u-self.transfer_fraction)/(1-self.transfer_fraction)) if phase in (0,3) else a
                f=feet[phase]+b*(feet[phase+1]-feet[phase])
                p=base[phase]+a*(base[phase+1]-base[phase])
                c=com[phase]+a*(com[phase+1]-com[phase])
                q,error=solve_joint_reference(row,f,p,env.lower.cpu().numpy(),env.upper.cpu().numpy())
                qrows.append(q);frows.append(f);brows.append(p);crows.append(c);errors.append(error)
            motor=np.asarray(qrows)@jb.T
            velocity=np.gradient(motor,1/(samples-1),axis=0)
            acceleration=np.gradient(velocity,1/(samples-1),axis=0)
            duration=max(1.2 if phase in (0,3) else .7,
                         np.abs(velocity).max()/3.,np.sqrt(np.abs(acceleration).max()/4.))*1.2
            qs.append(qrows);fs.append(frows);bs.append(brows);cs.append(crows);times.append(duration*time_scale)
        def tensor(x):return torch.tensor(np.asarray(x),device=env.device,dtype=torch.float32)
        self.q,self.feet,self.base,self.com=map(tensor,(qs,fs,bs,cs))
        self.base_rpy=torch.zeros_like(self.base)
        self.duration=tensor(times)
        self.max_ik_error_m=float(max(errors))
        self.max_foot_orientation_error_rad=None
        if self.max_ik_error_m>.012:raise RuntimeError('Joint reference failed its positional IK check')

    def interpolate(self,table,phase,elapsed):
        u=(elapsed/self.duration[phase]).clamp(0,1)*(self.samples-1)
        lo=u.long().clamp(max=self.samples-2)
        w=(u-lo).reshape((-1,)+(1,)*(table.ndim-2))
        return table[phase,lo]*(1-w)+table[phase,lo+1]*w

    def sample_com(self,phase,elapsed):
        return self.interpolate(self.com,phase,elapsed)

    def sample(self,phase,elapsed):
        return tuple(self.interpolate(t,phase,elapsed) for t in (self.q,self.feet,self.base))
