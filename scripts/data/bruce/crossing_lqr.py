"""Finite-horizon local feedback around a physical crossing (leg torque only).

Contact constraints are used to build the controller model, never imposed on
simulation. The free-base simulator still determines contacts and motion.
"""
import hashlib
from pathlib import Path
import numpy as np
import pinocchio as pin
from scipy.linalg import solve
from trajectory_crossing_controller import TrajectoryTracker


class CrossingLQR(TrajectoryTracker):
    def __init__(self,kinematics,run,delay_steps=0,effort=1.,gain_scale=1.):
        super().__init__(kinematics,run,kp=0,kd=0,imu_kp=0,imu_kd=0)
        self.delay_steps=delay_steps;self.gain_scale=gain_scale
        self.motor_error=np.zeros(10);self.last_input=np.zeros(10)
        self.qrefs=[];self.vrefs=[]
        for s in self.states:
            q=self.q0.copy();q[:3]=s[:3];q[3:7]=np.r_[s[4:7],s[3]]
            R=pin.Quaternion(q[3:7]).matrix();v=np.zeros(self.model.nv)
            v[:3]=R.T@s[17:20];v[3:6]=R.T@s[20:23]
            for iq,iv,slot in self.mapping:q[iq]=s[7+slot];v[iv]=s[23+slot]
            self.qrefs.append(q);self.vrefs.append(v)
        self.qrefs=np.array(self.qrefs);self.vrefs=np.array(self.vrefs)
        # Motor command -> joint generalized force, including differential drives.
        self.S=np.zeros((self.model.nv,10))
        for _,iv,slot in self.mapping:self.S[iv]=self.jb.T[slot]
        self.rotor=np.zeros(self.model.nv)
        for _,iv,slot in self.mapping:self.rotor[iv]=.00182*np.square(self.jb[:,slot]).sum()
        self.contacts=kinematics.contacts
        digest=hashlib.sha256(Path(__file__).read_bytes()+self.states.tobytes()+str(effort).encode()).hexdigest()
        cache=Path(run)/('lqr_'+digest[:16]+'.npz')
        if cache.exists():
            saved=np.load(cache);self.gains=saved['K'];self.As=saved['A'];self.Bs=saved['B']
        else:
            self.gains,self.As,self.Bs=self.build(effort)
            np.savez(cache,K=self.gains,A=self.As,B=self.Bs)
        print('LQR gain construction complete',len(self.gains),flush=True)

    def dynamics(self,q,v,tau,stance):
        m=self.model;d=self.data;n=m.nv
        pin.computeAllTerms(m,d,q,v)
        M=np.triu(d.M)+np.triu(d.M,1).T+np.diag(self.rotor);b=d.nle.copy()
        pin.computeJointJacobiansTimeVariation(m,d,q,v);pin.updateFramePlacements(m,d)
        Js=[];cs=[]
        for k in stance:
            for a,f in enumerate(self.contacts[2*k:2*k+2]):
                sel=slice(None) if a==0 else slice(1,3)
                J=pin.getFrameJacobian(m,d,f,pin.LOCAL_WORLD_ALIGNED)[:3][sel].copy()
                dJ=pin.getFrameJacobianTimeVariation(m,d,f,pin.LOCAL_WORLD_ALIGNED)[:3][sel].copy()
                Js.append(J);cs.append(-dJ@v)
        if not Js:return solve(M,tau-b,assume_a='pos',check_finite=False)
        J=np.concatenate(Js);c=np.concatenate(cs)
        # Redundant double-support directions have finite controller compliance.
        K=np.block([[M,-J.T],[-J,-np.eye(len(J))*1e-7]])
        return solve(K,np.r_[tau-b,-c],assume_a='sym',check_finite=False)[:n]

    def build(self,effort):
        n=self.model.nv;h=.005;alpha=1-np.exp(-h/.010)
        As=[];Bs=[];eps=1e-5
        for i in range(0,len(self.states),4):
            q=self.qrefs[i];v=self.vrefs[i];phase=int(self.phases[i])
            stance=[0] if phase==1 else [1] if phase==3 else [0,1]
            # Delay changing the model contact until the reference sole is down.
            pin.forwardKinematics(self.model,self.data,q);pin.updateFramePlacements(self.model,self.data)
            stance=[k for k in stance if self.data.oMf[self.frames[k]].translation[2]<.033]
            tau=np.zeros(n)
            for _,iv,slot in self.mapping:tau[iv]=self.commands[i,slot]
            aq=np.zeros((n,n));av=np.zeros((n,n))
            for col in range(n):
                e=np.eye(n)[col]*eps
                aq[:,col]=(self.dynamics(pin.integrate(self.model,q,e),v,tau,stance)-self.dynamics(pin.integrate(self.model,q,-e),v,tau,stance))/(2*eps)
                av[:,col]=(self.dynamics(q,v+e,tau,stance)-self.dynamics(q,v-e,tau,stance))/(2*eps)
            base=self.dynamics(q,v,np.zeros(n),stance)
            bt=np.column_stack([self.dynamics(q,v,self.S[:,col],stance)-base for col in range(10)])
            A=np.eye(2*n+10);B=np.zeros((2*n+10,10))
            A[:n,n:2*n]=h*np.eye(n)
            A[n:2*n,:n]=h*aq;A[n:2*n,n:2*n]+=h*av
            A[n:2*n,2*n:]=h*bt*(1-alpha)
            B[n:2*n]=h*bt*alpha
            A[2*n:,2*n:]=(1-alpha)*np.eye(10);B[2*n:]=alpha*np.eye(10)
            As.extend([A]*min(4,len(self.states)-i));Bs.extend([B]*min(4,len(self.states)-i))
            if i%160==0:print('LQR linearization',i,'/',len(self.states),flush=True)
        Q=np.diag(np.r_[np.array([30000,30000,3000,3000,3000,1000]),np.full(n-6,300.),
                              np.array([300,300,30,30,30,10]),np.full(n-6,2.),np.full(10,.01)])
        R=np.eye(10)*effort;P=Q.copy()*20;Ks=[]
        for A,B in zip(As[::-1],Bs[::-1]):
            K=solve(R+B.T@P@B,B.T@P@A,assume_a='pos',check_finite=False)
            P=Q+A.T@P@(A-B@K);P=(P+P.T)*.5;Ks.append(K)
        return np.array(Ks[::-1]),np.array(As),np.array(Bs)

    def command(self,state,reference):
        i=min(self.index,len(self.states)-1);j=max(0,i-self.delay_steps)
        R=pin.Quaternion(np.r_[state['base_quat'][1:],state['base_quat'][0]]).matrix()
        q=self.q0.copy();q[:3]=state['base_pos'];q[3:7]=np.r_[state['base_quat'][1:],state['base_quat'][0]]
        v=np.zeros(self.model.nv);v[:3]=R.T@state['base_vel'];v[3:6]=R.T@state['base_ang']
        for iq,iv,slot in self.mapping:q[iq]=state['dof_pos'][6+slot];v[iv]=state['dof_vel'][6+slot]
        error=np.r_[pin.difference(self.model,self.qrefs[j],q),v-self.vrefs[j],self.motor_error]
        for k in range(j,i):error=self.As[k]@error+self.Bs[k]@self.last_input
        du=-self.gain_scale*self.gains[i]@error
        du=np.clip(du,-3.,3.)
        alpha=1-np.exp(-.005/.010);self.motor_error=(1-alpha)*self.motor_error+alpha*du
        self.last_input=du
        torque=self.commands[i]+du@self.jb
        pin.forwardKinematics(self.model,self.data,q);pin.updateFramePlacements(self.model,self.data)
        pin.centerOfMass(self.model,self.data,q,v)
        self.debug=dict(phase=int(self.phases[i]),com=self.data.com[0].copy(),velocity=self.data.vcom[0].copy(),
            com_target=reference[1],feet=np.array([self.data.oMf[f].translation.copy() for f in self.frames]),
            foot_targets=reference[4],stance=np.flatnonzero(state['contact']).tolist())
        self.index+=1
        return torque
