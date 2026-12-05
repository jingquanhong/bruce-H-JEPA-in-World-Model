"""Support-gated two-step obstacle crossing; references only, no actuation.

Starts in the calibrated original standing pose. During double support it
lowers/loads a support foot smoothly, waits for measured capture-point and
velocity conditions, then swings the other leg. Touchdown gates each transfer.
"""
import numpy as np
from model_based_crossing import minjerk


def transition(start, target, seconds, duration):
    u=np.clip(seconds/duration,0,1)
    p=minjerk(u)
    v=30*u*u*(1-u)**2/duration if 0<u<1 else 0.
    a=60*u*(1-u)*(1-2*u)/duration**2 if 0<u<1 else 0.
    delta=np.asarray(target)-start
    return start+delta*p,delta*v,delta*a


class MeasuredCrossingPlan:
    def __init__(self,com,feet,far,height,clearance=.025,landing_margin=.08,
                 transfer=1.,swing=1.,second_swing=None,motion_height=.345,
                 cop_outward_bias=.004,settle_forward_bias=.005,
                 support_tolerance=.012,support_velocity_limit=.06,follow_support=False,**unused):
        self.com0=np.array(com);self.feet0=np.array(feet)
        self.feet1=self.feet0.copy();self.feet1[1,0]=far+landing_margin
        self.feet2=self.feet1.copy();self.feet2[0,0]=far+landing_margin+.015
        self.feet=self.feet0.copy();self.phase=0;self.stance=[0,1]
        self.stage=0;self.stage_start=0.;self.entered=False;self.stable_since=None
        self.shift_duration=transfer;self.swing_duration=swing
        self.second_swing=swing if second_swing is None else second_swing
        self.motion_height=motion_height;self.lift=height+clearance
        self.bias=cop_outward_bias;self.forward_bias=settle_forward_bias
        self.support_tolerance=support_tolerance;self.support_velocity_limit=support_velocity_limit
        self.follow_support=follow_support
        self.omega=np.sqrt(9.81/motion_height)
        self.ends=np.array([3.,6.,10.,14.,18.]) # bounded stage/overall time budgets
        self.solution=np.empty((0,));self.dt=.005;self.residual=0.
        self.c=self.com0.copy();self.cv=np.zeros(3);self.ca=np.zeros(3)
        self.events=[]

    def sample_feet(self,t):
        return self.phase,self.feet.copy(),self.stance.copy()

    def next_stage(self,t,measured):
        self.events.append(dict(stage=self.stage,completed_s=float(t),
            measured_com=np.asarray(measured['com']).tolist(),
            measured_velocity=np.asarray(measured['velocity']).tolist()))
        self.stage+=1;self.stage_start=t;self.entered=False;self.stable_since=None

    def sample(self,t,state,measured):
        measured=measured or dict(com=self.com0,velocity=np.zeros(3),feet=self.feet0)
        now=t-self.stage_start
        contacts=np.asarray(state['contact'],bool)
        if not self.entered:
            self.start_c=self.c.copy();self.start_feet=self.feet.copy()
            if self.stage in (0,3):
                support=0 if self.stage==0 else 1
                point=np.asarray(measured['feet'])[support]
                self.target_c=np.array([point[0]+.005,
                    point[1]+np.sign(point[1])*self.bias,self.motion_height])
            elif self.stage==6:
                self.target_c=np.r_[np.mean(self.feet[:,:2],axis=0)+[self.forward_bias,0],self.motion_height]
            elif self.stage==7:
                self.target_c=self.c.copy();self.target_c[2]=self.com0[2]
            self.entered=True
        fv=np.zeros((2,3));fa=fv.copy()
        if self.follow_support and self.stage in (0,1,2,3,4,5):
            support=0 if self.stage<3 else 1
            point=np.asarray(measured['feet'])[support]
            current=np.array([point[0]+.005,point[1]+np.sign(point[1])*self.bias,self.motion_height])
            if self.stage in (0,3):
                self.target_c+=.1*(current-self.target_c)
            else:
                self.c+=.1*(current-self.c)
        if self.stage in (0,3,6,7):
            self.phase=0 if self.stage==0 else 2 if self.stage==3 else 4
            self.stance=[0,1]
            duration=self.shift_duration if self.stage in (0,3) else 1.2
            self.c,self.cv,self.ca=transition(self.start_c,self.target_c,now,duration)
            if self.stage in (0,3):
                error=(np.asarray(measured['com'])+np.asarray(measured['velocity'])/self.omega-self.target_c)[:2]
                ready=(contacts.all() and np.max(np.abs(error))<self.support_tolerance
                    and np.linalg.norm(measured['velocity'][:2])<self.support_velocity_limit and now>=duration)
                self.stable_since=(t if self.stable_since is None else self.stable_since) if ready else None
                if self.stable_since is not None and t-self.stable_since>=.10:self.next_stage(t,measured)
                elif now>duration+2.:raise RuntimeError('Measured support transfer timed out at stage '+str(self.stage))
            elif now>=duration:self.next_stage(t,measured)
        elif self.stage in (1,4):
            active=1 if self.stage==1 else 0
            self.phase=1 if active==1 else 3;self.stance=[1-active]
            duration=self.swing_duration if active==1 else self.second_swing
            target=self.feet1[active] if active==1 else self.feet2[active]
            self.feet[active],fv[active],fa[active]=transition(self.start_feet[active],target,
                now-.15*duration,.7*duration)
            # C2 rise, level traversal, C2 descent. Horizontal progress clears
            # the obstacle before the trailing heel begins its descent.
            if now<.3*duration:
                z,dz,ddz=transition(0.,self.lift,now,.3*duration)
            elif now<.7*duration:z,dz,ddz=self.lift,0.,0.
            else:z,dz,ddz=transition(self.lift,0.,now-.7*duration,.3*duration)
            self.feet[active,2]+=z;fv[active,2]=dz;fa[active,2]=ddz
            self.cv[:]=0;self.ca[:]=0
            if now>=duration:self.next_stage(t,measured)
        elif self.stage in (2,5):
            self.phase=4;self.stance=[0,1];self.cv[:]=0;self.ca[:]=0
            ready=contacts.all()
            self.stable_since=(t if self.stable_since is None else self.stable_since) if ready else None
            if self.stable_since is not None and t-self.stable_since>=.12:
                self.feet=np.asarray(measured['feet']).copy();self.next_stage(t,measured)
            elif now>.8:raise RuntimeError('Measured touchdown timed out at stage '+str(self.stage))
        else:self.phase=4;self.stance=[0,1];self.cv[:]=0;self.ca[:]=0
        return self.phase,self.c.copy(),self.cv.copy(),self.ca.copy(),self.feet.copy(),fv,fa,self.stance.copy()
