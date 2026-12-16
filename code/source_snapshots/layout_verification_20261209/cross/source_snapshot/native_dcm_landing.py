"""Measured-state DCM foothold planning for one two-foot crossing.

The first foothold leaves a DCM offset for the second swing; the final foothold
captures the predicted DCM. Separation bounds are relative to the stance foot,
not to a fixed global Y coordinate. All outputs are high-level foot tasks.
"""
import numpy as np
from model_based_crossing import CaptureLanding


class DCMLanding:
    def __init__(self,plan,width=.13,tracking_gain=0.,latency=.01,adaptive_x=False,filter_tau=0.,final_forward_bias=0.,early_second_capture=False,lateral_capture_margin=0.):
        self.plan=plan;self.width=width;self.tracking_gain=tracking_gain;self.latency=latency
        self.segments=[None,None];self.landing_y=np.array([plan.feet2[0,1],plan.feet1[1,1]])
        self.update_time=0.;self.diagnostics=[]
        self.adaptive_x=adaptive_x;self.x_segments=[None,None]
        self.landing_x=np.array([plan.feet2[0,0],plan.feet1[1,0]])
        self.previous_velocity=None;self.previous_time=None;self.acceleration=np.zeros(3)
        self.filter_tau=filter_tau;self.filtered_dcm=None;self.filter_active=None
        if not 0<=final_forward_bias<=.04:raise ValueError('Invalid final capture forward bias')
        self.final_forward_bias=final_forward_bias
        self.early_second_capture=early_second_capture
        if not 0.<=lateral_capture_margin<=.025:raise ValueError('Invalid bounded lateral capture margin')
        self.lateral_capture_margin=float(lateral_capture_margin)

    def sample(self,t,reference,measured):
        phase,c,cv,ca,feet,fv,fa,stance=reference
        feet=feet.copy();fv=fv.copy();fa=fa.copy()
        now=measured.get('time',t)
        dt=0.
        if self.previous_time is not None:
            dt=now-self.previous_time
            if dt>1e-8:
                raw=np.asarray(measured['acceleration']) if measured.get('acceleration') is not None else (measured['velocity']-self.previous_velocity)/dt
                raw=np.clip(raw,-10,10)
                self.acceleration+=dt/(.04+dt)*(raw-self.acceleration)
        self.previous_time=now;self.previous_velocity=np.asarray(measured['velocity']).copy()
        if phase>=2:
            feet[1,1]=self.landing_y[1]
            if self.adaptive_x:feet[1,0]=self.landing_x[1]
        if phase in (1,3):
            active=1 if phase==1 else 0;support=1-active
            w=self.plan.omega
            dcm=np.asarray(measured['com'])[:2]+np.asarray(measured['velocity'])[:2]/w
            if self.filter_tau>0:
                if self.filtered_dcm is None or self.filter_active!=active:
                    self.filtered_dcm=dcm.copy();self.filter_active=active
                else:
                    self.filtered_dcm+=max(dt,0)/(self.filter_tau+max(dt,0))*(dcm-self.filtered_dcm)
                cop_xy=np.asarray(measured['support_feet'])[support,:2]
                # A LIP DCM grows exponentially about the support point. This
                # lead compensates the filter's lag for that motion model.
                dcm=cop_xy+(self.filtered_dcm-cop_xy)*(1+w*self.filter_tau)
            start=self.plan.ends[0 if phase==1 else 2]
            end=self.plan.ends[1 if phase==1 else 3]
            duration=end-start
            if self.segments[active] is None:
                target_y=feet[active,1]
                if self.early_second_capture and active==0:
                    # Use the full remaining swing for the measured capture
                    # target, rather than waiting 10% of the swing and then
                    # chasing it through 15 mm target increments.
                    cop=float(measured['support_feet'][support,1])
                    predicted=cop+(dcm[1]-cop)*np.exp(w*(end-t+self.latency))
                    support_y=float(measured['feet'][support,1])
                    target_y=float(np.clip(predicted,-.20,support_y-.045))
                    self.landing_y[active]=target_y
                self.segments[active]=(start,duration,CaptureLanding.polynomial(feet[active,1],0,0,target_y,duration))
                self.update_time=t
            s,T,a=self.segments[active]
            y,dy,ddy=CaptureLanding.evaluate(a,t-s,T)
            if self.adaptive_x:
                # Keep the verified lift-before-forward curve until the foot
                # has cleared the bar vertically. Replans start from its
                # current position/velocity/acceleration, preserving C2.
                if self.x_segments[active] is None:x,dx,ddx=feet[active,0],fv[active,0],fa[active,0]
                else:
                    sx,Tx,ax=self.x_segments[active];x,dx,ddx=CaptureLanding.evaluate(ax,t-sx,Tx)
            u=(t-start)/duration
            if .10<=u<=.90 and t>=self.update_time:
                xi=dcm[1]
                cop=float(measured['support_feet'][support,1])
                predicted=cop+(xi-cop)*np.exp(w*(end-t+self.latency))
                # After the first landing, leave exactly the offset that
                # reaches the other foot one swing later in the LIP model.
                offset=self.width*np.exp(-w*self.plan.second_swing) if active==1 else 0.
                target=predicted+offset-(self.lateral_capture_margin if active==0 else 0.)
                target+=self.tracking_gain*np.clip(y-measured['feet'][active,1],-.015,.015)
                support_y=float(measured['feet'][support,1])
                low,high=(support_y+.045,.20) if active==1 else (-.20,support_y-.045)
                target=float(np.clip(target,low,high))
                limits=getattr(self,'lateral_limits',None)
                if limits is not None:target=float(np.clip(target,*limits[active]))
                # Limit successive target changes as touchdown approaches.
                previous=self.landing_y[active]
                target=float(np.clip(target,previous-.015,previous+.015))
                if limits is not None:target=float(np.clip(target,*limits[active]))
                self.landing_y[active]=target
                self.segments[active]=(t,end-t,CaptureLanding.polynomial(y,dy,ddy,target,end-t))
                if self.adaptive_x and u>=.32:
                    remaining=end-t+self.latency
                    vx=float(measured['velocity'][0]);cx=float(measured['com'][0]);acc=float(self.acceleration[0])
                    xi_x=cx+vx*remaining+.5*acc*remaining**2+(vx+acc*remaining)/w
                    if active==1:
                        q=np.exp(-w*self.plan.second_swing)
                        target_x=(xi_x-q*(self.plan.feet2[0,0]+.02))/(1-q)
                        lower=self.plan.feet1[1,0];upper=lower+.075
                    else:
                        target_x=xi_x-.02+self.final_forward_bias;lower=self.plan.feet2[0,0];upper=lower+.09
                    target_x=float(np.clip(target_x,lower,upper))
                    self.landing_x[active]=float(np.clip(target_x,self.landing_x[active]-.015,self.landing_x[active]+.015))
                    self.x_segments[active]=(t,end-t,CaptureLanding.polynomial(x,dx,ddx,self.landing_x[active],end-t))
                self.update_time=t+.02
                self.diagnostics.append([t,active,xi,cop,predicted,target])
            feet[active,1]=y;fv[active,1]=dy;fa[active,1]=ddy
            if self.adaptive_x:feet[active,0]=x;fv[active,0]=dx;fa[active,0]=ddx
        elif phase==4:
            feet[:,1]=self.landing_y
            if self.adaptive_x:feet[:,0]=self.landing_x
        return phase,c,cv,ca,feet,fv,fa,stance
