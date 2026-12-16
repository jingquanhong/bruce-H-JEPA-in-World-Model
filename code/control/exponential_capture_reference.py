"""LIP capture reference whose nominal CoP equals the measured landing DCM.

A quintic position stop can require CoP outside a narrow sole even when the
DCM is capturable. The exponential has c+v/omega constant, a=-omega*v.
Physical contact and actuator constraints remain the WBC/plant's responsibility.
"""
import numpy as np
from model_based_crossing import CaptureLanding


class ExponentialCaptureReference:
    def __init__(self,omega,height_target=None,forward_bias=0.,vertical_mode='measured_stop'):
        self.omega=omega;self.height_target=height_target;self.forward_bias=forward_bias
        self.start=None;self.center_start=None;self.both_contacts=False
        if vertical_mode not in ('measured_stop','planned_hold'):raise ValueError('Unknown vertical capture mode')
        self.vertical_mode=vertical_mode

    def sample(self,t,position,velocity,feet):
        position=np.asarray(position);velocity=np.asarray(velocity);feet=np.asarray(feet)
        if self.start is None:
            self.start=t;self.p0=position.copy();self.v0=velocity.copy()
            self.capture=position[:2]+velocity[:2]/self.omega
            self.height=position[2] if self.height_target is None else self.height_target
            self.z=CaptureLanding.polynomial(position[2],velocity[2],0.,self.height,.6)
        elapsed=t-self.start;decay=np.exp(-self.omega*elapsed)
        v=self.v0.copy()*decay;c=self.p0.copy();a=-self.omega*v
        c[:2]=self.capture-self.v0[:2]/self.omega*decay
        # The preceding plan already requests this constant height and zero
        # vertical speed. Preserving measured UPWARD landing velocity here
        # would remove vertical damping and lift the unloaded leg off ground.
        if self.vertical_mode=='planned_hold':c[2]=self.height;v[2]=0.;a[2]=0.
        else:c[2],v[2],a[2]=CaptureLanding.evaluate(self.z,elapsed,.6)
        if (self.center_start is None and elapsed>=.9 and self.both_contacts
                and np.linalg.norm(velocity[:2])<.05):
            destination=c.copy();destination[:2]=feet[:,:2].mean(0);destination[0]+=self.forward_bias
            self.center_start=t;self.center=[CaptureLanding.polynomial(c[k],v[k],a[k],destination[k],1.4) for k in range(3)]
        if self.center_start is not None:c,v,a=np.asarray([CaptureLanding.evaluate(q,t-self.center_start,1.4) for q in self.center]).T
        return c,v,a
