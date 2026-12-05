"""Estimate effective gravity load from quiet encoder/IMU/current samples.

Only measured motor torque, joint state, attitude and binary contacts enter.
No simulator mass, contact-force truth or root actuation is read or applied.
The estimate is a model-compensation factor, not a certified scale reading.
"""
from collections import deque
import numpy as np
import pinocchio as pin
from bruce_hardware_frames import NATIVE_DH_TO_BEAR,native_jacobian


class StaticLoadEstimator:
    def __init__(self,wbc,vertices):
        self.model=wbc.model.copy();self.data=self.model.createData()
        self.q0=wbc.q0.copy();self.mapping=wbc.mapping
        self.frames=[self.model.getFrameId('ankle_pitch_link_'+s) for s in ('r','l')]
        self.vertices=[np.asarray(v) for v in vertices]
        self.nominal=[pin.Inertia(i.mass,i.lever.copy(),i.inertia.copy()) for i in wbc.model.inertias]
        self.calls=0;self.scale=1.;self.window=deque(maxlen=7);self.residual=None;self.confident=False

    def update(self,state,wbc,standing):
        self.calls+=1
        if not standing or self.calls<600 or self.calls%20:return
        torque=state.get('motor_torque_sensor_Nm')
        if torque is None:raise ValueError('Adaptive gravity load requires measured motor current/torque feedback')
        if (not np.all(state['contact']) or np.max(np.abs(state['dof_vel'][6:16]))>.12 or
                np.linalg.norm(state['base_vel'])>.025 or np.linalg.norm(state['base_ang'])>.08):return
        q=self.q0.copy();q[:3]=state['base_pos'];q[3:7]=np.r_[state['base_quat'][1:],state['base_quat'][0]]
        for iq,iv,slot in self.mapping:q[iq]=state['dof_pos'][6+slot]
        m,d=self.model,self.data
        gravity=pin.computeGeneralizedGravity(m,d,q).copy()
        pin.computeJointJacobians(m,d,q);pin.updateFramePlacements(m,d)
        contacts=[]
        for k,f in enumerate(self.frames):
            pose=d.oMf[f];world=self.vertices[k]@pose.rotation.T+pose.translation
            candidates=self.vertices[k][world[:,2]<world[:,2].min()+.0005]
            xs=(candidates@pose.rotation.T)[:,0]
            J=pin.getFrameJacobian(m,d,f,pin.LOCAL_WORLD_ALIGNED)
            for x in (xs.min(),xs.max()):
                offset=pose.rotation@candidates[np.abs(xs-x)<.001].mean(0)
                contacts.append(J[:3]-pin.skew(offset)@J[3:])
        velocity_map=NATIVE_DH_TO_BEAR@native_jacobian(state['dof_pos'][6:16])
        measured=np.r_[np.zeros(6),velocity_map.T@np.asarray(torque)]
        A=np.c_[gravity,-np.concatenate(contacts).T]
        solution=np.linalg.lstsq(A,measured,rcond=None)[0]
        eta=float(solution[0]);self.residual=float(np.linalg.norm(A@solution-measured))
        if not np.isfinite(eta) or not .75<=eta<=1.30 or self.residual>.75:return
        self.window.append(eta)
        if len(self.window)<5:return
        self.confident=float(np.std(self.window))<.03
        if not self.confident:return
        target=float(np.clip(np.median(self.window),.85,1.20))
        self.scale+=float(np.clip(.35*(target-self.scale),-.01,.01))
        for i,inertia in enumerate(self.nominal):
            if i:wbc.model.inertias[i]=pin.Inertia(inertia.mass*self.scale,inertia.lever,inertia.inertia*self.scale)
