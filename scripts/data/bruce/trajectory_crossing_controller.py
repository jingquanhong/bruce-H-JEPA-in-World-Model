"""Joint trajectory tracking plus IMU balance, through physical leg torques.

Reference is a successful free-base physics episode, not pose playback.
Default feedback uses encoders, IMU and binary contacts. Optional COM feedback
also uses the proprioceptive translation estimate required by the runner.
"""
from pathlib import Path
import h5py
import numpy as np
import pinocchio as pin


class TrajectoryTracker:
    def __init__(self,kinematics,run,kp=40.,kd=1.,imu_kp=8.,imu_kd=1.,
                 delay_steps=0,motor_pid=False,ki=0.,joint_scaling=False,stiff_hips=False,
                 com_kp=0.,com_kd=0.,hip_multiplier=1.,com_acc_limit=1.5,local_encoder=False):
        self.model=kinematics.model;self.data=self.model.createData()
        self.q0=kinematics.q0;self.frames=kinematics.frames;self.mapping=kinematics.mapping
        self.com0=kinematics.com0;self.feet0=kinematics.feet0
        states=[];commands=[];phases=[];coms=[];com_vels=[]
        for file in sorted((Path(run)/'traces').glob('*.h5')):
            with h5py.File(file) as h:
                states.append(h['controller_state_substeps'][:,0].reshape(-1,33))
                commands.append(h['action'][:,0].reshape(-1,10))
                phases.append(h['controller_diagnostics_substeps'][:,0,:,0].reshape(-1))
                diag=h['controller_diagnostics_substeps'][:,0].reshape(-1,24)
                coms.append(diag[:,1:4]);com_vels.append(diag[:,4:7])
        self.states=np.concatenate(states);self.commands=np.concatenate(commands)
        self.phases=np.concatenate(phases);self.index=0
        self.kp=kp;self.kd=kd;self.imu_kp=imu_kp;self.imu_kd=imu_kd
        self.delay_steps=delay_steps;self.motor_pid=motor_pid;self.ki=ki
        self.jb=kinematics.jb.copy();self.integral=np.zeros(10)
        self.reference_com=np.concatenate(coms);self.reference_com_v=np.concatenate(com_vels)
        self.com_kp=com_kp;self.com_kd=com_kd;self.mass=pin.computeTotalMass(self.model)
        self.com_acc_limit=com_acc_limit
        self.local_encoder=local_encoder
        if stiff_hips:
            self.kp=kp*np.array([1,10/3,10/3,5/3,1]*2)
            self.kd=kd*np.array([1,3,3,1.5,1]*2)
            self.kp[[1,2,6,7]]*=hip_multiplier;self.kd[[1,2,6,7]]*=hip_multiplier
        if joint_scaling:
            self.kp=kp*np.array([.05,1,1,.3,.05]*2)
            self.kd=kd*np.array([.08,1,1,.15,.08]*2)
        self.rotations=[];self.angular_jacobians=[];self.linear_jacobians=[];self.com_jacobians=[]
        m,d=self.model,self.data
        for s in self.states:
            q=self.q0.copy();q[:3]=s[:3];q[3:7]=np.r_[s[4:7],s[3]]
            for iq,_,slot in self.mapping:q[iq]=s[7+slot]
            pin.computeJointJacobians(m,d,q);pin.updateFramePlacements(m,d)
            self.rotations.append(pin.Quaternion(q[3:7]).matrix())
            jac=np.zeros((2,3,10));linear=np.zeros((2,3,10));Jcom=pin.jacobianCenterOfMass(m,d,q).copy();comj=np.zeros((3,10))
            for k,f in enumerate(self.frames):
                J=pin.getFrameJacobian(m,d,f,pin.LOCAL_WORLD_ALIGNED).copy()
                for _,iv,slot in self.mapping:
                    jac[k,:,slot]=J[3:,iv];linear[k,:,slot]=J[:3,iv];comj[:,slot]=Jcom[:,iv]
            self.angular_jacobians.append(jac)
            self.linear_jacobians.append(linear);self.com_jacobians.append(comj)
        self.rotations=np.asarray(self.rotations);self.angular_jacobians=np.asarray(self.angular_jacobians)
        self.linear_jacobians=np.asarray(self.linear_jacobians);self.com_jacobians=np.asarray(self.com_jacobians)

    def command(self,state,reference):
        i=min(self.index,len(self.states)-1);j=max(0,i-self.delay_steps);s=self.states[j]
        q_actual=state['dof_pos'][6:16];dq_actual=state['dof_vel'][6:16]
        dq_ref=s[23:33] if self.index<len(self.states) else np.zeros(10)
        joint_ref=s[7:17]
        if self.local_encoder:
            q_actual=state['local_encoder_q'];dq_actual=state['local_encoder_dq']
            joint_ref=self.states[i,7:17]
            dq_ref=self.states[i,23:33] if self.index<len(self.states) else np.zeros(10)
        omega_ref=s[20:23] if self.index<len(self.states) else np.zeros(3)
        R=pin.Quaternion(np.r_[state['base_quat'][1:],state['base_quat'][0]]).matrix()
        Rref=self.rotations[j]
        error=pin.log3(Rref@R.T)
        moment=self.imu_kp*np.array([1.,1.,.25])*error+self.imu_kd*np.array([1.,1.,.25])*(omega_ref-state['base_ang'])
        measured=np.asarray(state['contact'],dtype=bool)
        weights=measured.astype(float)/max(1,measured.sum())
        jac=np.einsum('ab,kbj->kaj',R@Rref.T,self.angular_jacobians[j])
        balance=-np.einsum('k,kij,i->j',weights,jac,moment)
        error_q=joint_ref-q_actual;error_v=dq_ref-dq_actual
        if self.motor_pid:
            em=error_q@self.jb.T;evm=error_v@self.jb.T
            self.integral+=em*.005
            integral=np.clip(self.ki*self.integral,-.5,.5)
            feedback=(self.kp*em+self.kd*evm+integral)@self.jb
        else:feedback=self.kp*error_q+self.kd*error_v
        # Kinematics below are diagnostic only; no translational state is used
        # above in the motor command.
        m,d=self.model,self.data;q=self.q0.copy();q[:3]=state['base_pos']
        q[3:7]=np.r_[state['base_quat'][1:],state['base_quat'][0]];v=np.zeros(m.nv)
        v[:3]=R.T@state['base_vel'];v[3:6]=R.T@state['base_ang']
        for iq,iv,slot in self.mapping:q[iq]=q_actual[slot];v[iv]=dq_actual[slot]
        pin.forwardKinematics(m,d,q);pin.updateFramePlacements(m,d);pin.centerOfMass(m,d,q,v)
        com_feedback=np.zeros(10)
        if self.com_kp or self.com_kd:
            cv_ref=self.reference_com_v[j] if self.index<len(self.states) else np.zeros(3)
            acc=self.com_kp*(self.reference_com[j]-d.com[0])+self.com_kd*(cv_ref-d.vcom[0])
            acc[2]=0.;force=self.mass*np.clip(acc,-self.com_acc_limit,self.com_acc_limit)
            J=np.einsum('ab,kbj->kaj',R@Rref.T,self.linear_jacobians[j])
            Jcom=(R@Rref.T)@self.com_jacobians[j]
            com_feedback=(Jcom-np.einsum('k,kij->ij',weights,J)).T@force
        command=self.commands[i]+feedback+balance+com_feedback
        self.debug=dict(phase=int(self.phases[i]),com=d.com[0].copy(),velocity=d.vcom[0].copy(),
            com_target=reference[1],feet=np.array([d.oMf[f].translation.copy() for f in self.frames]),
            foot_targets=reference[4],stance=np.flatnonzero(measured).tolist(),
            balance_torque=balance.copy(),tracking_error=joint_ref-q_actual)
        self.index+=1
        return command
