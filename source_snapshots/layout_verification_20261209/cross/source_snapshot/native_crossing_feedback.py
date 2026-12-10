"""High-level preview correction for the saved BRUCE WBC; no motor or robot I/O.

The native WBC has position feedback in double support, but primarily velocity
feedback in single support. A preview position/velocity pair alone therefore
does not reproduce the acceleration assumed by the preview model. This adapter
expresses preview acceleration and bounded position correction through that
existing velocity task. The native WBC remains the only actuator command writer.
"""
import numpy as np
from model_based_crossing import CrossingPlan,minjerk


class QuasistaticCrossingPlan(CrossingPlan):
    """Shift COM over the measured stance foot before each isolated swing.

    This candidate trades speed for lower lift-off velocity and lower motor
    speed. All movement remains through foot/COM tasks sent to native WBC.
    """
    def __init__(self,com,feet,far,height,clearance,landing_margin,transfer,swing,
                 middle,second_swing,swing_profile,x_delay,landing_targets=None,crouch=.025):
        self.com0=np.array(com);self.feet0=np.array(feet);self.feet1=self.feet0.copy()
        self.feet1[1,0]=far+landing_margin;self.feet2=self.feet1.copy()
        self.feet2[0,0]=far+landing_margin+.015
        if landing_targets is not None:
            self.feet1[1]=landing_targets[1];self.feet2=self.feet1.copy();self.feet2[0]=landing_targets[0]
        self.ends=np.cumsum([transfer,swing,middle,second_swing,1.6])
        self.swing=swing;self.second_swing=second_swing;self.height=height+clearance
        self.swing_profile=swing_profile;self.x_delay=x_delay
        self.dt=.01;self.omega=np.sqrt(9.81/(com[2]-crouch))
        self.cop_outward_bias=0.;self.settle_forward_bias=0.
        self.targets=[self.com0.copy() for _ in range(3)]
        self.targets[0][:2]=self.feet0[0,:2]+[.025,0]
        self.targets[1][:2]=self.feet1[1,:2]+[.005,0]
        self.targets[2][:2]=self.feet2[:,:2].mean(0)
        for target in self.targets:target[2]-=crouch

    @staticmethod
    def interpolate(start,end,u,duration):
        u=float(np.clip(u,0,1));delta=end-start
        return (start+minjerk(u)*delta,
                30*u*u*(1-u)**2*delta/duration,
                60*u*(1-u)*(1-2*u)*delta/duration**2)

    def sample(self,t):
        phase,feet,stance=self.sample_feet(t)
        if phase==0:
            c,v,a=self.interpolate(self.com0,self.targets[0],t/self.ends[0],self.ends[0])
        elif phase==1:c,v,a=self.targets[0].copy(),np.zeros(3),np.zeros(3)
        elif phase==2:
            duration=self.ends[2]-self.ends[1]
            if getattr(self,'middle_coefficients',None) is None:
                c,v,a=self.interpolate(self.targets[0],self.targets[1],(t-self.ends[1])/duration,duration)
            else:
                from model_based_crossing import CaptureLanding
                c,v,a=np.asarray([CaptureLanding.evaluate(coeff,t-self.ends[1],duration)
                    for coeff in self.middle_coefficients]).T
        elif phase==3:c,v,a=self.targets[1].copy(),np.zeros(3),np.zeros(3)
        else:
            duration=self.ends[4]-self.ends[3]
            c,v,a=self.interpolate(self.targets[1],self.targets[2],(t-self.ends[3])/duration,duration)
        eps=.001;fm=self.sample_feet(max(0,t-eps))[1];fp=self.sample_feet(t+eps)[1]
        return phase,c,v,a,feet,(fp-fm)/(2*eps),np.clip((fp-2*feet+fm)/eps**2,-30,30),stance


class TerminalBalanceReference:
    """Capture measured landing momentum, then smoothly return to foot center.

    Only COM references change. The same native WBC continues computing motor
    commands; this does not write a base pose, apply support, or move a foot.
    """
    def __init__(self,omega,duration=.6,forward_bias=0.,height_target=None):
        self.omega=omega;self.duration=duration;self.start=None;self.coefficients=None
        self.center_start=None;self.center_coefficients=None;self.target=None
        self.forward_bias=forward_bias
        self.height_target=height_target
        if height_target is not None and not .2<=height_target<=.5:raise ValueError('Invalid terminal COM height')

    def sample(self,t,position,velocity,feet):
        from model_based_crossing import CaptureLanding
        position=np.asarray(position);velocity=np.asarray(velocity);feet=np.asarray(feet)
        if self.start is None:
            self.start=t;target=position.copy()
            if self.height_target is not None:target[2]=self.height_target
            target[:2]+=velocity[:2]/self.omega
            # Toe/heel support extends along X; Y stays between ankle centers.
            low=np.array([feet[:,0].min()-.02,feet[:,1].min()+.004])
            high=np.array([feet[:,0].max()+.035,feet[:,1].max()-.004])
            target[:2]=np.clip(target[:2],low,high);self.target=target
            self.coefficients=[CaptureLanding.polynomial(position[k],velocity[k],0.,target[k],self.duration) for k in range(3)]
        elapsed=t-self.start
        if elapsed>=self.duration+.3 and self.center_start is None and np.linalg.norm(velocity[:2])<.08:
            self.center_start=t;destination=self.target.copy();destination[:2]=feet[:,:2].mean(0)
            destination[0]+=self.forward_bias
            self.center_coefficients=[CaptureLanding.polynomial(self.target[k],0.,0.,destination[k],1.4) for k in range(3)]
        if self.center_start is not None:
            samples=[CaptureLanding.evaluate(a,t-self.center_start,1.4) for a in self.center_coefficients]
        else:samples=[CaptureLanding.evaluate(a,elapsed,self.duration) for a in self.coefficients]
        values=np.asarray(samples).T
        # The polynomial's endpoint derivatives are zero. Clamp time via the
        # shared evaluator so a completed handoff becomes native standing.
        return values[0],values[1],values[2]


class DCMStandingReference:
    """Measured-state landing capture using a feasible two-foot support polygon.

    The native double-support velocity task expresses this acceleration via
    corrected_com_velocity. No external support wrench or position is applied.
    """
    def __init__(self,omega):self.omega=omega;self.height=None;self.last_cop=None

    @staticmethod
    def support_hull(feet):
        points=sorted({(float(foot[0]+x),float(foot[1]+y)) for foot in feet
            for x in (-.025,.045) for y in (-.006,.006)})
        def cross(o,a,b):return (a[0]-o[0])*(b[1]-o[1])-(a[1]-o[1])*(b[0]-o[0])
        lower=[];upper=[]
        for point in points:
            while len(lower)>=2 and cross(lower[-2],lower[-1],point)<=0:lower.pop()
            lower.append(point)
        for point in reversed(points):
            while len(upper)>=2 and cross(upper[-2],upper[-1],point)<=0:upper.pop()
            upper.append(point)
        return np.asarray(lower[:-1]+upper[:-1])

    @staticmethod
    def project(point,hull):
        nearest=None;distance=np.inf;inside=True
        for start,end in zip(hull,np.roll(hull,-1,axis=0)):
            edge=end-start;relative=point-start
            if edge[0]*relative[1]-edge[1]*relative[0]<0:inside=False
            fraction=np.clip(relative@edge/(edge@edge),0.,1.)
            candidate=start+fraction*edge;error=float(np.sum((candidate-point)**2))
            if error<distance:distance=error;nearest=candidate
        return point.copy() if inside else nearest

    def sample(self,t,position,velocity,feet):
        position=np.asarray(position);velocity=np.asarray(velocity);feet=np.asarray(feet)
        if self.height is None:self.height=position[2]
        center=feet[:,:2].mean(0)+np.array([.01,0.])
        dcm=position[:2]+velocity[:2]/self.omega
        cop=self.project(2*dcm-center,self.support_hull(feet))
        self.last_cop=cop.copy()
        c=position.copy();c[2]=self.height
        v=velocity.copy();v[2]=0.
        acceleration=np.r_[np.clip(self.omega**2*(position[:2]-cop),-3.,3.),0.]
        return c,v,acceleration


def acceleration_com_velocity(reference,position,velocity,phase,rotation,kp=50.,kd=14.,correction_limit=.4):
    """Express one COM acceleration law through the native velocity interface.

    Subtract feedback already supplied by native WBC. Its double-support
    Kp=50 must not be counted a second time. Use measured body axes for its
    single-support translation gain switch, including the 5mm/s threshold.
    """
    _,target,reference_velocity,reference_acceleration,*_=reference
    target=np.asarray(target);reference_velocity=np.asarray(reference_velocity)
    error=target[:2]-np.asarray(position)[:2];velocity=np.asarray(velocity)
    acceleration=np.asarray(reference_acceleration)[:2]+kp*error+kd*(reference_velocity[:2]-velocity[:2])
    goal=reference_velocity.copy()
    if phase==0:goal[:2]=velocity[:2]+(acceleration-50.*error)/10.
    else:
        forward=np.asarray(rotation)[:2,0].copy();forward/=np.linalg.norm(forward)
        lateral=np.array([-forward[1],forward[0]])
        vf=float(forward@velocity[:2]);af=float(forward@acceleration)
        ef=float(np.clip(forward@error,-.05,.05))
        candidates=[vf+af/5.,vf+(af-2.*ef)/10.]
        valid=[abs(candidates[0])<.005,abs(candidates[1])>=.005]
        if valid[0]:v_forward=candidates[0]
        elif valid[1]:v_forward=candidates[1]
        else:
            # The native threshold is discontinuous. Choose the candidate
            # whose actual native acceleration is closest to the request.
            actual=[(10.*(v-vf)+2.*ef) if abs(v)>=.005 else 5.*(v-vf) for v in candidates]
            v_forward=candidates[int(abs(actual[1]-af)<abs(actual[0]-af))]
        v_lateral=float(lateral@velocity[:2])+float(lateral@acceleration)/5.
        goal[:2]=forward*v_forward+lateral*v_lateral
    correction=np.clip(goal[:2]-reference_velocity[:2],-correction_limit,correction_limit)
    goal[:2]=reference_velocity[:2]+correction
    return goal,np.r_[correction,0.]


def corrected_com_velocity(reference, measured_position, native_phase,
                           body_rotation, gain=1., correction_limit=.4):
    _,position,velocity,acceleration,*_=reference
    position=np.asarray(position);velocity=np.asarray(velocity)
    acceleration=np.asarray(acceleration)
    correction=np.zeros(3)
    if native_phase==0:
        # Retain native Kp=50,Kd=10 and compensate its measured residual
        # tracking error through the existing velocity task.
        correction[:2]=(acceleration[:2]+30*(position[:2]-np.asarray(measured_position)[:2]))/10.
    else:
        # Match saved translation_feedback.py: forward Kp=2,Kd=10 when
        # requested speed >= 5 mm/s, otherwise Kp=0,Kd=5. Lateral Kp=0,Kd=5.
        forward=np.asarray(body_rotation)[:2,0].copy()
        forward/=np.linalg.norm(forward)
        lateral=np.array([-forward[1],forward[0]])
        moving=abs(float(forward@velocity[:2]))>=.005
        error=position[:2]-np.asarray(measured_position)[:2]
        for direction,kd,kp in ((forward,10. if moving else 5.,2. if moving else 0.),
                                (lateral,5.,0.)):
            requested=float(direction@(acceleration[:2]+(30.-kp)*error))/kd
            correction[:2]+=direction*requested
    correction[:2]=np.clip(gain*correction[:2],-correction_limit,correction_limit)
    return velocity+correction,correction
