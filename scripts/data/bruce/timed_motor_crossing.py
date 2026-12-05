"""Timed ten-motor trajectory with encoder/IMU feedback; no robot I/O.

The reference is indexed by monotonic elapsed time, never by walking speed.
Units are raw BEAR output radians, radians/second and feedforward Nm.
"""
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation


class TimedMotorCrossing:
    def __init__(self, trajectory, imu_kp=8., imu_kd=1., motor_kp=0., motor_kd=0.,com_kp=0.,com_kd=0.,mass=4.53,stance_adaptive=False,com_vertical=False):
        with np.load(Path(trajectory), allow_pickle=False) as z:
            self.arrays = {k: z[k].copy() for k in z.files}
        a = self.arrays
        self.time = a['time_s']
        if len(self.time) < 2 or self.time[0] != 0 or np.any(np.diff(self.time) <= 0):
            raise ValueError('Require strictly increasing time starting at zero')
        for key in ('position_rad', 'velocity_rad_s', 'feedforward_Nm'):
            if a[key].shape != (len(self.time), 10) or not np.isfinite(a[key]).all():
                raise ValueError('Invalid ten-motor trajectory: '+key)
        gains=np.array([imu_kp,imu_kd,motor_kp,motor_kd,com_kp,com_kd,mass])
        if not np.isfinite(gains).all() or np.any(gains<0) or not 3.<=mass<=6.:
            raise ValueError('Invalid feedback gains/mass')
        self.imu_kp, self.imu_kd = imu_kp, imu_kd
        self.motor_kp, self.motor_kd = motor_kp, motor_kd
        self.com_kp,self.com_kd,self.mass=com_kp,com_kd,mass
        self.stance_adaptive=stance_adaptive;self.com_vertical=com_vertical
        self.swing_offset={};self.previous_stance=np.ones(2,dtype=bool)
        self.debug = {}
        self.start_blend=None
        self.feedback_ramp_s=0.
        self.com_origin_offset=None

    def configure_start(self, motor_request, seconds=1.5, feedback_ramp_s=0.):
        request=np.asarray(motor_request,dtype=float)
        if request.shape!=(30,) or not np.isfinite(request).all() or not .5<=seconds<=3:
            raise ValueError('Invalid initial motor command or blend duration')
        self.start_blend=(request.copy(),float(seconds))
        if not np.isfinite(feedback_ramp_s) or not 0<=feedback_ramp_s<=3:
            raise ValueError('Invalid feedback ramp duration')
        self.feedback_ramp_s=float(feedback_ramp_s)

    @property
    def duration(self):
        return float(self.time[-1])

    def sample(self, elapsed,blend_start=True):
        if not np.isfinite(elapsed) or elapsed < 0:
            raise ValueError('Invalid elapsed time')
        t = min(float(elapsed), self.duration)
        i = min(int(np.searchsorted(self.time, t, side='right')-1), len(self.time)-2)
        dt = self.time[i+1]-self.time[i]
        u = (t-self.time[i])/dt
        a = self.arrays
        # Cubic Hermite interpolation keeps angle and its supplied derivative
        # continuous at each 5 ms knot. Velocity is its analytical derivative.
        q0, q1 = a['position_rad'][i:i+2]
        v0, v1 = a['velocity_rad_s'][i:i+2]
        q = (2*u**3-3*u*u+1)*q0+(u**3-2*u*u+u)*dt*v0
        q += (-2*u**3+3*u*u)*q1+(u**3-u*u)*dt*v1
        v = (6*u*u-6*u)*q0/dt+(3*u*u-4*u+1)*v0
        v += (-6*u*u+6*u)*q1/dt+(3*u*u-2*u)*v1
        def lerp(key):
            return a[key][i]*(1-u)+a[key][i+1]*u
        if elapsed >= self.duration:
            v = np.zeros(10)
        ff=lerp('feedforward_Nm')
        if blend_start and self.start_blend is not None:
            initial,T=self.start_blend
            if elapsed<T:
                s=elapsed/T
                h=1-10*s**3+15*s**4-6*s**5
                dh=(-30*s*s+60*s**3-30*s**4)/T
                g=T*(s-6*s**3+8*s**4-3*s**5)
                dg=1-18*s*s+32*s**3-15*s**4
                eq=initial[10:20]-a['position_rad'][0]
                ev=initial[20:]-a['velocity_rad_s'][0]
                q=q+h*eq+g*ev;v=v+dh*eq+dg*ev
                ff=initial[:10]*h+ff*(1-h)
        return q, v, ff, i, u

    def command(self, elapsed, motor_q, motor_v, body_R, body_omega, contacts,paused=False,com_position=None,com_velocity=None):
        motor_q, motor_v = np.asarray(motor_q), np.asarray(motor_v)
        body_R, body_omega = np.asarray(body_R), np.asarray(body_omega)
        contacts = np.asarray(contacts, dtype=bool)
        if motor_q.shape != (10,) or motor_v.shape != (10,) or body_R.shape != (3,3) or body_omega.shape != (3,) or contacts.shape != (2,):
            raise ValueError('Invalid feedback shapes')
        if not all(np.isfinite(x).all() for x in (motor_q,motor_v,body_R,body_omega)):
            raise ValueError('Nonfinite encoder/IMU feedback')
        q, v, ff, i, u = self.sample(elapsed)
        if paused:v=np.zeros(10)
        a = self.arrays
        # Quaternion shortest-arc interpolation, independent of any world
        # translation or simulator root-position feedback.
        quat0, quat1 = a['body_quat_xyzw'][i:i+2]
        if np.dot(quat0,quat1) < 0:quat1 = -quat1
        quat = (1-u)*quat0+u*quat1; quat /= np.linalg.norm(quat)
        desired_R = Rotation.from_quat(quat).as_matrix()
        desired_w = a['body_omega'][i]*(1-u)+a['body_omega'][i+1]*u
        if elapsed >= self.duration or paused:desired_w = np.zeros(3)
        error = Rotation.from_matrix(desired_R@body_R.T).as_rotvec()
        moment = np.array([1.,1.,.25])*(self.imu_kp*error+self.imu_kd*(desired_w-body_omega))
        maps = a['motor_moment_map'][i]*(1-u)+a['motor_moment_map'][i+1]*u
        supported=contacts & a['stance'][i]
        weights = supported.astype(float)/max(1,supported.sum())
        balance = np.einsum('k,kji,i->j',weights,maps,moment)
        # BEAR's existing P=10 A/rad,D=1 A/(rad/s) servo is retained.
        # These are additional host terms, if explicitly configured.
        host = self.motor_kp*(q-motor_q)+self.motor_kd*(v-motor_v)
        com_feedback=np.zeros(10)
        if self.com_kp or self.com_kd:
            cq,cv,_,_,_=self.sample(elapsed,blend_start=False)
            if paused:cv=np.zeros(10)
            J=a['relative_com_motor_J'][i]*(1-u)+a['relative_com_motor_J'][i+1]*u
            Jr=a['relative_com_rotation_J'][i]*(1-u)+a['relative_com_rotation_J'][i+1]*u
            J=np.einsum('k,kij->ij',weights,J);Jr=np.einsum('k,kij->ij',weights,Jr)
            e=J@(motor_q-cq)-Jr@error
            ev=J@(motor_v-cv)+Jr@(body_omega-desired_w)
            if com_position is not None:
                cp=np.asarray(com_position);cv_measured=np.asarray(com_velocity)
                if cp.shape!=(3,) or cv_measured.shape!=(3,) or not np.isfinite(np.r_[cp,cv_measured]).all():
                    raise ValueError('Invalid proprioceptive COM observation')
                if self.com_origin_offset is None:self.com_origin_offset=cp-a['reference_com'][0]
                target=a['reference_com'][i]*(1-u)+a['reference_com'][i+1]*u+self.com_origin_offset
                target_v=a['reference_com_velocity'][i]*(1-u)+a['reference_com_velocity'][i+1]*u
                if paused or elapsed>=self.duration:target_v=np.zeros(3)
                e=cp-target;ev=cv_measured-target_v
            acc=-self.com_kp*e-self.com_kd*ev
            if not self.com_vertical:acc[2]=0
            com_feedback=J.T@(self.mass*np.clip(acc,-2.,2.))
        if self.stance_adaptive:
            for k in range(2):
                ix=slice(5*k,5*k+5)
                if a['stance'][i,k]:
                    # Position and velocity servos contribute zero stance
                    # torque. The timed feedforward and balance terms act
                    # through the motors, as in native direct-force control.
                    host[ix]=1.*(q[ix]-motor_q[ix])
                    q[ix]=motor_q[ix];v[ix]=motor_v[ix]
                else:
                    if self.previous_stance[k]:self.swing_offset[k]=(elapsed,motor_q[ix]-q[ix])
                    if k in self.swing_offset:
                        began,delta=self.swing_offset[k];s=np.clip((elapsed-began)/.12,0,1)
                        h=1-10*s**3+15*s**4-6*s**5
                        dh=(-30*s*s+60*s**3-30*s**4)/.12
                        q[ix]+=h*delta;v[ix]+=dh*delta
                        host[ix]+=self.motor_kp*h*delta+self.motor_kd*dh*delta
            self.previous_stance=a['stance'][i].copy()
        weight=1.
        if self.feedback_ramp_s:
            x=np.clip(elapsed/self.feedback_ramp_s,0.,1.)
            weight=10*x**3-15*x**4+6*x**5
        ff = ff+weight*(balance+host+com_feedback)
        self.debug = dict(time_s=min(float(elapsed),self.duration), phase=int(a['phase'][i]),
                          reference_index=i, motor_error_rad=(q-motor_q).copy(),
                          balance_Nm=balance.copy(), host_feedback_Nm=host.copy(),
                          com_feedback_Nm=com_feedback.copy(),
                          desired_rotation=desired_R.copy())
        return np.r_[ff,q,v]


class ContactGatedMotorCrossing(TimedMotorCrossing):
    """Same motor curve; wait for actual landing before lifting the next foot."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        phases=self.arrays['phase'].astype(int)
        self.boundaries=[(self.time[i],int(phases[i])) for i in range(1,len(phases))
                         if phases[i] in (1,3,4) and phases[i-1]!=phases[i]]
        self.clock=0.;self.last_wall=None;self.contact_time=np.zeros(2)
        self.wait_since=None;self.passed=set();self.touchdown_offset=np.zeros(10)

    def command(self, elapsed,motor_q,motor_v,body_R,body_omega,contacts):
        dt=0. if self.last_wall is None else elapsed-self.last_wall
        if not 0<=dt<=.03:raise ValueError('Invalid motor trajectory clock interval')
        self.last_wall=elapsed
        contacts=np.asarray(contacts,dtype=bool)
        self.contact_time=np.where(contacts,self.contact_time+dt,0.)
        proposed=self.clock+dt;paused=False;velocity_offset=np.zeros(10)
        for boundary,phase in self.boundaries:
            if boundary in self.passed or proposed<boundary:continue
            # Phase1: right support. Phase3: left support. Do not lift a
            # support foot while the previously swinging foot is still up.
            support=1 if phase==3 else 0
            q,_,_,i,u=self.sample(max(0,boundary-.005))
            error=np.max(abs(q+self.touchdown_offset-np.asarray(motor_q)))
            tilt=float(np.degrees(np.arccos(np.clip(body_R[2,2],-1,1))))
            ready=self.contact_time[support]>=.04 and contacts.all() and error<.18 and tilt<8.
            if ready:
                self.passed.add(boundary);self.wait_since=None;continue
            self.clock=max(0.,boundary-.005);paused=True
            if self.wait_since is None:self.wait_since=elapsed
            if elapsed-self.wait_since>1.2:
                raise RuntimeError('Landing/support was not ready within1.2s; next swing withheld')
            if not contacts[support] and elapsed-self.wait_since>.04:
                # Bounded downward search of the foot that should have landed.
                # It changes real joint goals; it does not invent contact.
                direction=self.arrays['touchdown_motor_per_m'][i,support]
                depth=min(.01,.012*(elapsed-self.wait_since-.04))
                desired=direction*depth
                velocity_offset=(desired-self.touchdown_offset)/max(dt,.001)
                self.touchdown_offset=desired
            break
        if not paused:self.clock=proposed
        drive=super().command(self.clock,motor_q,motor_v,body_R,body_omega,contacts,paused=paused)
        drive[10:20]+=self.touchdown_offset;drive[20:]+=velocity_offset
        drive[:10]+=self.motor_kp*self.touchdown_offset+self.motor_kd*velocity_offset
        self.debug.update(reference_clock_s=self.clock,waiting_for_landing=paused,
                          contact_stable_s=self.contact_time.copy(),touchdown_motor_offset=self.touchdown_offset.copy())
        return drive


class MotorRequestLimiter:
    """Same bounded command calculation for physics and onboard execution.

    The torque-speed line and I-squared-time budget are engineering proxies,
    not an identified firmware or thermal model.
    """
    def __init__(self):
        self.dose=np.zeros(10);self.burst=np.zeros(10);self.clipped=0

    def command(self, request, motor_q, motor_v, voltage, dt):
        request=np.asarray(request,dtype=float).copy()
        motor_q=np.asarray(motor_q);motor_v=np.asarray(motor_v)
        if request.shape!=(30,) or not all(np.isfinite(x).all() for x in (request,motor_q,motor_v)):
            raise ValueError('Nonfinite motor command/feedback')
        if not 14.5<=voltage<=16.8:
            raise ValueError('Voltage outside operating range: %.6f V' % voltage)
        if not 0<dt<=.015:
            raise ValueError('Control cycle outside operating range: %.6f s' % dt)
        low=np.full(10,-3.);high=np.full(10,3.);low[[0,5]]=0;high[[0,5]]=np.pi
        if np.any(motor_q<low) or np.any(motor_q>high) or np.max(abs(motor_v))>10:
            raise ValueError('Measured motor angle/speed outside range')
        if np.any(request[10:20]<low+.02) or np.any(request[10:20]>high-.02) or np.max(abs(request[20:]))>9.5:
            raise ValueError('Target motor angle/speed outside range')
        servo=.35*(10*(request[10:20]-motor_q)+(request[20:]-motor_v))
        total=request[:10]+servo
        no_load_speed=27.3*voltage*2*np.pi/60
        peak=np.where(self.burst<1.5,10.46,3.5)
        cap=peak*np.where(total*motor_v>0,np.maximum(0,1-abs(motor_v)/no_load_speed),1.)
        remaining=np.maximum(0,10.46**2*1.5-self.dose)
        cap=np.minimum(cap,np.sqrt(remaining/dt))
        bounded=np.clip(total,-cap,cap)
        self.clipped+=int(np.any(abs(total-bounded)>1e-9))
        request[:10]=np.clip(bounded-servo,-10.46,10.46)
        self.dose+=dt*bounded**2;self.burst+=dt*(abs(bounded)>3.5)
        if np.max(self.dose)>=10.46**2*1.5-.01:
            raise ValueError('Motor current-duration budget exhausted')
        return request
