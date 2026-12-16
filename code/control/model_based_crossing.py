"""Finite-horizon LIP plan and floating-base WBC; no learning or hardware I/O.

The architecture follows BRUCE's DCM/WBC walking controller. Contact forces
below are optimization variables, never forces applied to the floating base.
"""
import numpy as np
import scipy.sparse as sp
from scipy.spatial import ConvexHull
import osqp
import inspect


_OSQP_RAISE_ERROR='raise_error' in inspect.signature(osqp.OSQP.solve).parameters


def solve_osqp_compatible(solver):
    """Keep the board's saved OSQP 0.6 and desktop OSQP 1.x environments."""
    return solver.solve(raise_error=False) if _OSQP_RAISE_ERROR else solver.solve()


def minjerk(u):
    u = np.clip(u,0,1)
    return u**3*(10-15*u+6*u*u)


class CrossingPlan:
    def __init__(self, com, feet, far=.11, height=.01, swing=.4, transfer=.8,
                 middle=.15, landing_margin=.10, clearance=.025, dt=.01, settle_forward_bias=0.,
                 swing_profile='plateau', x_delay=0., cop_outward_bias=0., second_swing=None,
                 landing_targets=None,initial_velocity=None):
        self.dt=dt
        velocity0=np.zeros(3) if initial_velocity is None else np.asarray(initial_velocity,dtype=float)
        if velocity0.shape!=(3,) or not np.isfinite(velocity0).all():raise ValueError('Invalid initial COM velocity')
        # This LIP has constant height; only horizontal initial velocity enters
        # the dynamics. Keep the saved effective reference consistent with it.
        self.velocity0=velocity0.copy();self.velocity0[2]=0.
        self.com0=np.array(com);self.feet0=np.array(feet)
        self.feet1=self.feet0.copy();self.feet1[1,0]=far+landing_margin
        self.feet2=self.feet1.copy();self.feet2[0,0]=far+landing_margin+.015
        if landing_targets is not None:
            targets=np.asarray(landing_targets,dtype=float)
            if targets.shape!=(2,3) or not np.isfinite(targets).all():
                raise ValueError('Require two finite ankle landing targets')
            self.feet1[1]=targets[1];self.feet2=self.feet1.copy();self.feet2[0]=targets[0]
        self.second_swing=swing if second_swing is None else second_swing
        self.ends=np.cumsum([transfer,swing,middle,self.second_swing,1.6])
        self.height=height+clearance
        self.swing=swing
        if swing_profile not in ('plateau','cycloid') or not 0<=x_delay<.45:
            raise ValueError('Invalid swing profile or horizontal delay')
        self.swing_profile=swing_profile
        self.x_delay=x_delay
        self.cop_outward_bias=cop_outward_bias
        self.settle_forward_bias=settle_forward_bias
        self.N=int(np.ceil(self.ends[-1]/dt))
        N=self.N;size=3*N+2
        self.size=size
        self.omega=np.sqrt(9.81/self.com0[2]);w=self.omega
        a=np.cosh(w*dt);b=np.sinh(w*dt)
        rows=[];cols=[];vals=[];rhs=[]
        def row(entries,target):
            k=len(rhs)
            for col,value in entries:rows.append(k);cols.append(col);vals.append(value)
            rhs.append(target)
        for axis in range(2):
            off=axis*size
            row([(off,1)],com[axis]);row([(off+N+1,1)],velocity0[axis])
            for i in range(N):
                row([(off+i+1,1),(off+i,-a),(off+N+1+i,-b/w),(off+2*N+2+i,a-1)],0)
                row([(off+N+2+i,1),(off+i,-w*b),(off+N+1+i,-a),(off+2*N+2+i,w*b)],0)
            row([(off+N,1)],np.mean(self.feet2[:,axis]));row([(off+2*N+1,1)],0)
        eq=sp.coo_matrix((vals,(rows,cols)),shape=(len(rhs),2*size)).tocsc()
        A=[eq];lo=list(rhs);hi=list(rhs)
        for i in range(N):
            _,f,stance=self.sample_feet(i*dt)
            # Each foot's toe/heel line; double support uses their convex hull.
            points=np.array([[f[k,0]+dx,f[k,1]+np.sign(f[k,1])*cop_outward_bias]
                             for k in stance for dx in (-.025,.04)])
            if len(stance)==1:
                equations=np.array([[1,0,-points[:,0].max()],[-1,0,points[:,0].min()]])
                rr=sp.lil_matrix((1,2*size));rr[0,size+2*N+2+i]=1
                support_y=points[0,1]
                A.append(rr.tocsc());lo.append(support_y);hi.append(support_y)
            else:
                equations=ConvexHull(points).equations
            for ax,ay,c in equations:
                rr=sp.lil_matrix((1,2*size));rr[0,2*N+2+i]=ax;rr[0,size+2*N+2+i]=ay
                A.append(rr.tocsc());lo.append(-np.inf);hi.append(-c)
        P=sp.eye(2*size,format='lil')*.001
        q=np.zeros(2*size)
        for axis in range(2):
            off=axis*size
            for i in range(N+1):
                P[off+N+1+i,off+N+1+i]=.15
            # Smooth the COP without suppressing the required rapid transfer.
            for i in range(N):
                j=off+2*N+2+i;P[j,j]+=.01
                if i:
                    P[j,j]+=1;P[j-1,j-1]+=1;P[j,j-1]-=1;P[j-1,j]-=1
        solver=osqp.OSQP();solver.setup(P=sp.triu(2*P.tocsc()),q=q,A=sp.vstack(A,format='csc'),
            l=np.array(lo),u=np.array(hi),verbose=False,eps_abs=1e-6,eps_rel=1e-6,max_iter=50000)
        result=solve_osqp_compatible(solver)
        if result.info.status_val not in (1,2):raise RuntimeError('LIP plan: '+result.info.status)
        self.solution=result.x.reshape(2,size)
        self.residual=float(max(getattr(result.info,'prim_res',getattr(result.info,'pri_res',np.inf)),
                                getattr(result.info,'dual_res',getattr(result.info,'dua_res',np.inf))))

    def sample_feet(self,t):
        if t<self.ends[0]:return 0,self.feet0.copy(),[0,1]
        if t<self.ends[1]:phase,feet,active,start=1,self.feet0.copy(),1,self.ends[0]
        elif t<self.ends[2]:return 2,self.feet1.copy(),[0,1]
        elif t<self.ends[3]:phase,feet,active,start=3,self.feet1.copy(),0,self.ends[2]
        else:return 4,self.feet2.copy(),[0,1]
        target=self.feet1 if active==1 else self.feet2
        u=(t-start)/(self.swing if active==1 else self.second_swing)
        feet[active]+=(target[active]-feet[active])*minjerk((u-self.x_delay)/(1-2*self.x_delay))
        lift=(np.sin(np.pi*np.clip(u,0,1))**2 if self.swing_profile=='cycloid' else
              minjerk(u/.25) if u<.25 else 1. if u<.75 else minjerk((1-u)/.25))
        feet[active,2]+=self.height*lift
        return phase,feet,[1-active]

    def sample(self,t):
        phase,feet,stance=self.sample_feet(t)
        N=self.N;u=np.clip(t/self.dt,0,N);i=min(int(u),N-1);s=u-i
        c=self.com0.copy();v=np.zeros(3);acc=np.zeros(3)
        for axis in range(2):
            arr=self.solution[axis]
            c[axis]=(1-s)*arr[i]+s*arr[i+1]
            v[axis]=(1-s)*arr[N+1+i]+s*arr[N+2+i]
            p=arr[2*N+2+min(i,N-1)]
            acc[axis]=self.omega**2*(c[axis]-p)
        if phase==4 or t>=N*self.dt:
            c[:2]=np.mean(self.feet2[:,:2],axis=0);v[:]=0;acc[:]=0
            c[0]+=self.settle_forward_bias
        eps=.001
        fm=self.sample_feet(max(0,t-eps))[1];fp=self.sample_feet(t+eps)[1]
        fv=(fp-fm)/(2*eps);fa=(fp-2*feet+fm)/eps**2
        # At a contact switch the curve is C2, but floating-point stage
        # selection can amplify numerical differentiation; physical cap only.
        return phase,c,v,acc,feet,fv,np.clip(fa,-30,30),stance


class CaptureLanding:
    """Measured DCM-error correction of the first landing, with C2 replans.

    This modifies only leg task references. No simulator forces or pose writes.
    The nominal COM preview is retained; final standing uses the adjusted feet.
    """
    def __init__(self,plan,gain=.5,second_gain=0.,early_capture=False,first_bias=0.,adapt_start=.45,recenter_seconds=0.):
        self.plan=plan;self.gains=[second_gain,gain];self.segments=[None,None];self.next_update=0.
        self.landing_y=np.array([plan.feet2[0,1],plan.feet1[1,1]])
        self.initial_y=self.landing_y.copy()
        self.last_error=0.
        self.early_capture=early_capture;self.standing_target=None
        self.first_bias=first_bias;self.adapt_start=adapt_start
        self.recenter_seconds=recenter_seconds;self.recenter_start=None
        self.max_correction=.045
        self.minimum_first_y=.055
        self.adaptive_foot_width=False

    @staticmethod
    def polynomial(position,velocity,acceleration,target,duration):
        T=duration
        a=np.array([position,velocity*T,acceleration*T*T/2,0.,0.,0.])
        a[3:]=np.linalg.solve(np.array([[1,1,1],[3,4,5],[6,12,20]]),
            [target-a[:3].sum(),-a[1]-2*a[2],-2*a[2]])
        return a

    @staticmethod
    def evaluate(a,t,duration):
        u=np.clip(t/duration,0,1)
        return (np.polynomial.polynomial.polyval(u,a),
                np.polynomial.polynomial.polyval(u,np.arange(1,6)*a[1:])/duration,
                np.polynomial.polynomial.polyval(u,np.arange(2,6)*np.arange(1,5)*a[2:])/duration**2)

    def sample(self,t,reference,measured):
        phase,c,cv,ca,feet,fv,fa,stance=reference
        feet=feet.copy();fv=fv.copy();fa=fa.copy()
        if phase>=2:feet[1,1]=self.landing_y[1]
        if phase in (1,3) and self.gains[1 if phase==1 else 0]:
            active=1 if phase==1 else 0
            start=self.plan.ends[0 if phase==1 else 2];end=self.plan.ends[1 if phase==1 else 3];duration=end-start
            initial=self.initial_y[active]
            if self.segments[active] is None:
                self.segments[active]=(start,duration,self.polynomial(initial,0,0,initial,duration))
                self.next_update=t
            s,T,a=self.segments[active];y,dy,ddy=self.evaluate(a,t-s,T)
            u=(t-start)/duration
            if measured is not None and self.adapt_start<=u<=.83 and t>=self.next_update:
                w=self.plan.omega
                xi=measured['com'][1]+measured['velocity'][1]*(1/w+.005)
                xi_ref=c[1]+cv[1]/w
                self.last_error=float(xi-xi_ref)
                delta=np.clip(self.gains[active]*np.exp(w*(end-t))*self.last_error,-self.max_correction,self.max_correction)
                right_upper=min(.08,self.landing_y[1]-.045) if self.adaptive_foot_width else -.045
                target=float(np.clip(initial+delta+self.first_bias,self.minimum_first_y,.18) if active==1 else
                             np.clip(initial+delta,-.18,right_upper))
                self.landing_y[active]=target
                self.segments[active]=(t,end-t,self.polynomial(y,dy,ddy,target,end-t))
                self.next_update=t+.02
            feet[active,1]=y;fv[active,1]=dy;fa[active,1]=ddy
        if phase==4:
            feet[:,1]=self.landing_y
            c=c.copy();c[1]=np.mean(feet[:,1])
        if self.early_capture and phase==3:
            u=(t-self.plan.ends[2])/(self.plan.ends[3]-self.plan.ends[2])
            blend=minjerk((u-.4)/.4)
            c=c.copy();cv=cv.copy();ca=ca.copy()
            # Stop tracking the slow COM tail behind the landed feet before
            # touchdown. Blend feedback objectives, not simulator states.
            c[0]=(1-blend)*c[0]+blend*(np.mean(self.plan.feet2[:,0])+self.plan.settle_forward_bias)
            cv[0]*=1-blend;ca[0]*=1-blend
        if self.early_capture and phase==4 and measured is not None:
            if self.standing_target is None:
                xi=measured['com'][:2]+measured['velocity'][:2]/self.plan.omega
                low=np.array([feet[:,0].min()-.02,feet[:,1].min()+.02])
                high=np.array([feet[:,0].max()+.035,feet[:,1].max()-.02])
                self.standing_target=np.clip(xi,low,high)
            target=self.standing_target.copy()
            if self.recenter_seconds:
                ready=(len(measured['stance'])==2 and np.linalg.norm(measured['velocity'])<.12
                       and t>self.plan.ends[3]+.25)
                if self.recenter_start is None and ready:self.recenter_start=t
                if self.recenter_start is not None:
                    blend=minjerk((t-self.recenter_start)/self.recenter_seconds)
                    destination=np.mean(feet[:,:2],axis=0)+[self.plan.settle_forward_bias,0.]
                    target=(1-blend)*target+blend*destination
            c=c.copy();c[:2]=target
        return phase,c,cv,ca,feet,fv,fa,stance


class WalkingWBC:
    def __init__(self,row,attitude_scale=.5,com_weight=1.,swing_weight=100.,stance_weight=1000.,
                 contact_aware=False,stance_kp=0.,hard_contact=False,foot_attitude_weight=1.,
                 predictive_speed_limit=0.,landing_priority=False,hip_yaw_weight=0.,posture_weight=0.,
                 mesh_contacts=False,stance_orientation_weight=0.,com_damping_scale=1.,native_frames=False,
                 controller_mass_scale=1.):
        # The preview/landing planner is also used on native NumPy-1 BRUCE.
        # Pinocchio belongs only to this separate offline WBC implementation.
        import pinocchio as pin
        import bruce_expert as bx
        from qualification import BEAR_TO_JOINT_RIGHT, BEAR_TO_JOINT_LEFT
        self.pin=pin
        self.q0=bx.row_to_pin(row)
        self.model=bx._PIN['model'].copy()
        m=self.model
        if not .75 <= controller_mass_scale <= 1.30:
            raise ValueError('Controller mass scale outside experimental bounds')
        for i in range(1,m.njoints):
            inertia=m.inertias[i]
            m.inertias[i]=pin.Inertia(inertia.mass*controller_mass_scale,
                inertia.lever,inertia.inertia*controller_mass_scale)
        self.frames=[m.getFrameId('ankle_pitch_link_'+s) for s in ('r','l')]
        self.mapping=[(m.joints[i].idx_q,m.joints[i].idx_v,bx._ROW_SLOT[m.names[i]])
                      for i in range(2,m.njoints) if m.names[i] in bx._ROW_SLOT]
        d=m.createData();pin.forwardKinematics(m,d,self.q0);pin.updateFramePlacements(m,d)
        self.foot_rot=[d.oMf[f].rotation.copy() for f in self.frames]
        self.feet0=np.array([d.oMf[f].translation.copy() for f in self.frames])
        self.com0=pin.centerOfMass(m,d,self.q0).copy()
        self.contacts=[]
        for k,f in enumerate(self.frames):
            frames=[]
            for j,x in enumerate((-.03,.045)):
                local=self.foot_rot[k].T@np.array([x,0,-.025])
                old=m.frames[f]
                placement=old.placement*pin.SE3(np.eye(3),local)
                frames.append(m.addFrame(pin.Frame(f'contact_{k}_{j}',old.parentJoint,f,placement,pin.OP_FRAME)))
            self.contacts+=frames
        self.data=m.createData();self.attitude_scale=attitude_scale
        self.com_weight=com_weight;self.swing_weight=swing_weight;self.stance_weight=stance_weight
        self.contact_aware=contact_aware;self.stance_kp=stance_kp
        self.hard_contact=hard_contact;self.stance_anchors={}
        self.foot_attitude_weight=foot_attitude_weight;self.contact_age=np.full(2,1000)
        self.predictive_speed_limit=predictive_speed_limit
        self.landing_priority=landing_priority
        self.hip_yaw_weight=hip_yaw_weight;self.posture_weight=posture_weight
        self.mesh_contacts=mesh_contacts;self.stance_orientation_weight=stance_orientation_weight
        self.com_damping_scale=com_damping_scale
        self.native_frames=native_frames
        self.rotor_diagonal=None
        self.persistent_qp=False
        self.persistent_solver=None
        self.com_integral_gain=0.
        self.com_integral=np.zeros(3)
        self.com_integral_axes=np.ones(3)
        if mesh_contacts:
            from crossing_contact_estimator import ContactEstimator
            self.sole_vertices=ContactEstimator(m,self.q0,bx.URDF).vertices
        self.jb=np.zeros((10,10));self.jb[:5,:5]=np.linalg.inv(BEAR_TO_JOINT_RIGHT);self.jb[5:,5:]=np.linalg.inv(BEAR_TO_JOINT_LEFT)
        self.motor_map=np.zeros((10,m.nv))
        self.motor_velocity_map=np.zeros((10,m.nv))
        self.bj=np.zeros((10,10));self.bj[:5,:5]=BEAR_TO_JOINT_RIGHT;self.bj[5:,5:]=BEAR_TO_JOINT_LEFT
        for _,iv,slot in self.mapping:
            self.motor_map[:,iv]=self.bj.T[:,slot]
            self.motor_velocity_map[:,iv]=self.jb[:,slot]

    def command(self,state,reference):
        pin=self.pin
        phase,c,cv,ca,feet,fv,fa,stance=reference
        m,d=self.model,self.data
        q=self.q0.copy();q[:3]=state['base_pos'];q[3:7]=np.r_[state['base_quat'][1:],state['base_quat'][0]]
        R=pin.Quaternion(q[3:7]).matrix();v=np.zeros(m.nv)
        v[:3]=R.T@state['base_vel'];v[3:6]=R.T@state['base_ang']
        for iq,iv,slot in self.mapping:q[iq]=state['dof_pos'][6+slot];v[iv]=state['dof_vel'][6+slot]
        if self.native_frames:
            from bruce_hardware_frames import native_jacobian, NATIVE_DH_TO_BEAR
            self.jb=NATIVE_DH_TO_BEAR@native_jacobian(state['dof_pos'][6:16])
            self.bj=np.linalg.inv(self.jb)
            for _,iv,slot in self.mapping:
                self.motor_map[:,iv]=self.bj.T[:,slot]
                self.motor_velocity_map[:,iv]=self.jb[:,slot]
        pin.computeAllTerms(m,d,q,v);M=np.triu(d.M)+np.triu(d.M,1).T;bias=d.nle.copy()
        for _,iv,slot in self.mapping:M[iv,iv]+=(self.rotor_diagonal[slot] if self.rotor_diagonal is not None else .00182*np.square(self.jb[:,slot]).sum())
        pin.computeJointJacobiansTimeVariation(m,d,q,v);pin.updateFramePlacements(m,d)
        scheduled_stance=list(stance)
        if self.contact_aware:
            # A scheduled touchdown is not a contact measurement. Continue
            # lowering an elevated foot; do not predict ground forces on it.
            measured=state.get('contact',np.zeros(2,dtype=bool))
            self.contact_age=np.where(measured,0,self.contact_age+1)
            stance=[k for k in stance if measured[k] or
                    (self.contact_age[k]<=3 and d.oMf[self.frames[k]].translation[2]<=feet[k,2]+.006) or
                    (phase<4 and d.oMf[self.frames[k]].translation[2] <= feet[k,2]+.003)]
        mesh_points=[]
        if self.mesh_contacts:
            for k,f in enumerate(self.frames):
                pose=d.oMf[f];J=pin.getFrameJacobian(m,d,f,pin.LOCAL_WORLD_ALIGNED).copy()
                dJ=pin.getFrameJacobianTimeVariation(m,d,f,pin.LOCAL_WORLD_ALIGNED).copy()
                world=self.sole_vertices[k]@pose.rotation.T+pose.translation
                candidates=self.sole_vertices[k][world[:,2]<world[:,2].min()+.0005]
                xs=(candidates@pose.rotation.T)[:,0]
                for x in (xs.min(),xs.max()):
                    point=candidates[np.abs(xs-x)<.001].mean(0);offset=pose.rotation@point
                    Jp=J[:3]-pin.skew(offset)@J[3:]
                    dJp=dJ[:3]-pin.skew(offset)@dJ[3:]-pin.skew(np.cross(J[3:]@v,offset))@J[3:]
                    mesh_points.append((Jp,dJp,pose.translation+offset))
            Jc=np.concatenate([point[0] for point in mesh_points])
        else:
            Jc=np.concatenate([pin.getFrameJacobian(m,d,f,pin.LOCAL_WORLD_ALIGNED)[:3].copy() for f in self.contacts])
        size=m.nv+12;dyn=np.c_[M,-Jc.T]
        P=np.diag(np.r_[np.full(m.nv,1e-4),np.full(12,1e-3)]);linear=np.zeros(size)
        def task(J,target,weight):
            P[:m.nv,:m.nv]+=J.T@np.diag(np.broadcast_to(weight,len(target)))@J
            linear[:m.nv]-=J.T@(np.broadcast_to(weight,len(target))*target)
        Jcom=pin.jacobianCenterOfMass(m,d,q).copy();pin.centerOfMass(m,d,q,v,np.zeros(m.nv))
        com=d.com[0].copy();vc=d.vcom[0].copy();bc=d.acom[0].copy()
        if self.com_integral_gain:
            self.com_integral=np.clip(self.com_integral+self.com_integral_gain*.005*(c-com)*self.com_integral_axes,-.025,.025)
        kp=np.array([50,50,150]) if len(stance)==2 or self.com_weight>1 else np.array([0,0,150])
        kd=np.array([10,10,15]) if len(stance)==2 or self.com_weight>1 else np.array([5,5,15])
        kd=kd*np.array([self.com_damping_scale,self.com_damping_scale,1.])
        task(Jcom,ca+kp*(c-com+self.com_integral)+kd*(cv-vc)-bc,
             np.array([max(50,self.com_weight),max(50,self.com_weight),max(100,self.com_weight)])
             if len(stance)==2 else np.array([self.com_weight,self.com_weight,max(100,self.com_weight)]))
        Ag=pin.computeCentroidalMap(m,d,q).copy();dAg=pin.computeCentroidalMapTimeVariation(m,d,q,v).copy()
        momentum=Ag@v
        task(Ag[3:],-np.array([10,10,1])*momentum[3:]-(dAg@v)[3:],1.)
        kpR=np.array([1000*self.attitude_scale,1000*self.attitude_scale,200])
        kdR=np.array([100*np.sqrt(self.attitude_scale),100*np.sqrt(self.attitude_scale),20])
        roll_scale=float(getattr(self,'body_roll_gain_scale',1.))
        kpR[0]*=roll_scale;kdR[0]*=np.sqrt(roll_scale)
        task(np.eye(m.nv)[3:6],kpR*pin.log3(R.T)-kdR*v[3:6],10.)
        for iq,iv,slot in self.mapping:
            if self.posture_weight:
                task(np.eye(m.nv)[iv:iv+1],np.array([10*(self.q0[iq]-q[iq])-5*v[iv]]),self.posture_weight)
            if slot in (0,5) and self.hip_yaw_weight:
                task(np.eye(m.nv)[iv:iv+1],np.array([100*(self.q0[iq]-q[iq])-20*v[iv]]),self.hip_yaw_weight)
        hard_rows=[];hard_targets=[]
        for k,f in enumerate(self.frames):
            J=pin.getFrameJacobian(m,d,f,pin.LOCAL_WORLD_ALIGNED).copy()
            dJ=pin.getFrameJacobianTimeVariation(m,d,f,pin.LOCAL_WORLD_ALIGNED).copy()
            if k in stance:
                if k not in self.stance_anchors:
                    self.stance_anchors[k]=[d.oMf[p].translation.copy() for p in self.contacts[2*k:2*k+2]]
                for j,contact in enumerate(self.contacts[2*k:2*k+2]):
                    if self.mesh_contacts:
                        Jp,dJp,position=mesh_points[2*k+j]
                        target=-dJp@v-20*(Jp@v)
                        target[2]-=self.stance_kp*position[2]
                    else:
                        Jp=pin.getFrameJacobian(m,d,contact,pin.LOCAL_WORLD_ALIGNED)[:3].copy()
                        dJp=pin.getFrameJacobianTimeVariation(m,d,contact,pin.LOCAL_WORLD_ALIGNED)[:3].copy()
                        desired=self.stance_anchors[k][j]
                        target=-dJp@v-20*(Jp@v)+self.stance_kp*(desired-d.oMf[contact].translation)
                    if self.hard_contact:
                        # Two rigid points have five independent contact
                        # directions. Avoid an inconsistent redundant sixth
                        # acceleration equality under numerical drift.
                        keep=slice(None) if j==0 else slice(1,3)
                        hard_rows.append(np.c_[Jp[keep],np.zeros((3 if j==0 else 2,12))])
                        hard_targets.extend(target[keep])
                    else:task(Jp,target,self.stance_weight)
                if self.stance_orientation_weight:
                    er=pin.log3((d.oMf[f].rotation@self.foot_rot[k].T).T)
                    if getattr(self,'track_stance_roll',False):
                        task(J[3:6],np.array([150,150,100])*er-np.array([20,20,15])*(J[3:6]@v)-(dJ@v)[3:6],self.stance_orientation_weight)
                    else:task(J[4:6],np.array([150,100])*er[1:]-np.array([20,15])*(J[4:6]@v)-(dJ@v)[4:6],self.stance_orientation_weight)
            else:
                self.stance_anchors.pop(k,None)
                landing=self.contact_aware and phase==4 and k in scheduled_stance
                goal=feet[k].copy();goal_v=fv[k].copy();gain=np.array([500,500,250])
                weight=self.swing_weight
                if self.landing_priority and phase==3 and fv[k,2]<-.05 and feet[k,2]<self.feet0[k,2]+.035:
                    gain[2]=400;weight=max(weight,2*self.com_weight)
                if landing:
                    # Finish touchdown through the motor task, even when COM
                    # tracking would otherwise leave the ankle hovering.
                    goal[2]-=.003;goal_v[2]=-.08;gain[2]=400
                    weight=max(weight,2*self.com_weight)
                task(J[:3],fa[k]+gain*(goal-d.oMf[f].translation)+
                     30*(goal_v-J[:3]@v)-dJ[:3]@v,weight)
                canonical=d.oMf[f].rotation@self.foot_rot[k].T
                er=pin.log3(canonical.T)
                orientation_weight=self.foot_attitude_weight if phase==3 else 1.
                task(J[4:6],np.array([100,300])*er[1:]-np.array([10,30])*(J[4:6]@v)-(dJ@v)[4:6],orientation_weight)
        A=[dyn[:6]];lo=list(-bias[:6]);hi=list(-bias[:6])
        if hard_rows:
            A.extend(hard_rows);lo.extend(hard_targets);hi.extend(hard_targets)
        if self.predictive_speed_limit:
            motor_v=self.motor_velocity_map@v
            A.append(np.c_[self.motor_velocity_map,np.zeros((10,12))])
            lo.extend((-self.predictive_speed_limit-motor_v)/.04)
            hi.extend((self.predictive_speed_limit-motor_v)/.04)
        # Joint and coupled BEAR limits are both constraints, not clipping a
        # root wrench after optimization.
        A.extend([dyn[6:],self.motor_map@dyn]);lo.extend(-10.45-bias[6:]);hi.extend(10.45-bias[6:])
        lo.extend(-10.45-self.motor_map@bias);hi.extend(10.45-self.motor_map@bias)
        for j in range(4):
            fmax=100. if j//2 in stance else 0.
            row=np.zeros((1,size));row[0,m.nv+3*j+2]=1
            A.append(row);lo.append(0.);hi.append(fmax)
            for axis in (0,1):
                for sign in (-1,1):
                    row=np.zeros((1,size));row[0,m.nv+3*j+axis]=sign;row[0,m.nv+3*j+2]=-.65
                    A.append(row);lo.append(-np.inf);hi.append(0.)
        scale=max(self.com_weight,self.swing_weight,self.stance_weight,1.)
        if self.persistent_qp:
            if self.persistent_solver is None:
                from reusable_wbc_qp import ReusableWBCQP
                self.persistent_solver=ReusableWBCQP()
            result=self.persistent_solver.solve(2*P/scale,2*linear/scale,
                np.concatenate(A),np.array(lo),np.array(hi))
        else:
            solver=osqp.OSQP();solver.setup(P=sp.triu(sp.csc_matrix(2*P/scale)),q=2*linear/scale,
                A=sp.csc_matrix(np.concatenate(A)),l=np.array(lo),u=np.array(hi),
                verbose=False,eps_abs=1e-4,eps_rel=1e-4,max_iter=4000,polishing=False)
            result=solve_osqp_compatible(solver)
        if result.info.status_val not in (1,2):raise RuntimeError('Walking WBC: '+result.info.status)
        tau=dyn@result.x+bias
        command=np.zeros(10)
        for _,iv,slot in self.mapping:command[slot]=tau[iv]
        self.debug=dict(phase=phase,com=com.copy(),com_target=c,velocity=vc.copy(),
                        feet=np.array([d.oMf[f].translation.copy() for f in self.frames]),
                        foot_targets=feet,qp_residual=float(result.info.prim_res),
                        contact_forces=result.x[m.nv:].reshape(4,3),stance=stance,
                        scheduled_stance=scheduled_stance)
        return command
