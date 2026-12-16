"""Analytic contact/actuator feasibility of learned state forecasts.

No physics-engine step, pose assignment, support force or motor writer exists
here. Contact forces are hypothetical QP variables in inverse dynamics only.
Assumed friction, inertia, voltage and thermal proxies remain explicit.
"""

from tools.project_paths import relocate as relocate_recorded_paths
import numpy as np
import scipy.sparse as sp
import osqp
from scipy.spatial.transform import Rotation


class PredictiveDynamicsScreen:
    def __init__(self,mass_scale=1.,friction=.8,voltage=14.8):
        import pinocchio as pin
        import bruce_expert as bx
        from bruce_geometry_decoder import DEFAULT_GEOMETRY
        import json
        if bx._PIN['model'] is None:bx.row_to_pin(np.zeros(22))
        self.pin=pin;self.model=bx._PIN['model'].copy();self.data=self.model.createData()
        self.mapping=[]
        for i in range(2,self.model.njoints):
            name=self.model.names[i]
            if name in bx._ROW_SLOT:self.mapping.append((bx._ROW_SLOT[name],self.model.joints[i].idx_q,self.model.joints[i].idx_v))
        self.canonical_v_indices=np.array([iv for slot,iq,iv in sorted(self.mapping)])
        if sorted(x[0] for x in self.mapping)!=list(range(10)):raise ValueError('Expected ten canonical leg joints')
        for i in range(1,self.model.njoints):
            inertia=self.model.inertias[i]
            self.model.inertias[i]=pin.Inertia(inertia.mass*mass_scale,inertia.lever,inertia.inertia*mass_scale)
        self.frames=[self.model.getFrameId('ankle_pitch_link_'+s) for s in ('r','l')]
        self.corners=relocate_recorded_paths(json.loads(DEFAULT_GEOMETRY.read_text()))['corners']
        self.friction=friction;self.voltage=voltage

    def state(self,p):
        q=np.zeros(self.model.nq);v=np.zeros(self.model.nv);quaternion=p[20:24]/np.linalg.norm(p[20:24])
        R=Rotation.from_quat(np.r_[quaternion[1:],quaternion[0]]).as_matrix()
        q[:3]=p[32:35];q[3:7]=np.r_[quaternion[1:],quaternion[0]]
        v[:3]=R.T@p[27:30];v[3:6]=R.T@p[24:27]
        for slot,iq,iv in self.mapping:q[iq]=p[slot];v[iv]=p[10+slot]
        return q,v

    def evaluate(self,current,future,actions,dose=None,burst=None,dt=.02):
        """Check 80ms samples over a 240ms forecast, including terminal state."""
        from bruce_hardware_frames import motor_state,NATIVE_BEAR_TO_DH,native_jacobian,NATIVE_DH_TO_BEAR
        from model_based_crossing import solve_osqp_compatible
        p=np.asarray(future);actions=np.asarray(actions).reshape(len(p),10,13)
        states=[self.state(x) for x in np.vstack([current,p])];records=[]
        for index in range(3,len(p),4):
            q,v=states[index+1];previous_v=states[max(0,index-1)][1]
            acceleration=(v-previous_v)/(dt*(index+1-max(0,index-1)))
            required=np.asarray(self.pin.rnea(self.model,self.data,q,v,acceleration)).copy()
            Jnative=native_jacobian(p[index,:10]);vm=NATIVE_DH_TO_BEAR@Jnative
            required[self.canonical_v_indices]+=.00182*np.square(vm).sum(0)*acceleration[self.canonical_v_indices]
            self.pin.forwardKinematics(self.model,self.data,q);self.pin.updateFramePlacements(self.model,self.data)
            phase=int(round(float(np.median(actions[index,:,0]))));jacobians=[]
            for side,frame in enumerate(self.frames):
                if phase==1 and side==1 or phase==2 and side==0:continue
                transform=self.data.oMf[frame]
                vertices=np.asarray(self.corners[side])@transform.rotation.T+transform.translation
                J=np.asarray(self.pin.computeFrameJacobian(self.model,self.data,q,frame,self.pin.LOCAL_WORLD_ALIGNED))
                # Keep sole width: reducing four corners to one toe/heel line
                # would spuriously forbid any lateral contact moment.
                sole=vertices[vertices[:,2]<=vertices[:,2].min()+.001]
                for point in sole:
                    if point[2]>.006:continue
                    offset=point-transform.translation
                    cross=np.array([[0,-offset[2],offset[1]],[offset[2],0,-offset[0]],[-offset[1],offset[0],0]])
                    jacobians.append(J[:3]-cross@J[3:])
            if not jacobians:
                records.append(dict(future_s=(index+1)*dt,feasible=False,reason='no predicted ground support'));continue
            J=np.vstack(jacobians);n=J.shape[0]
            motor_map=NATIVE_BEAR_TO_DH.T@np.linalg.inv(Jnative.T)
            raw_q,motor_v=motor_state(p[index,:10],p[index,10:20])
            peak=np.full(10,10.46)
            if burst is not None:peak=np.where(np.asarray(burst)>=1.5,3.5,peak)
            if dose is not None:peak=np.minimum(peak,np.sqrt(np.maximum(0,10.46**2*1.5-np.asarray(dose))/.24))
            envelope=peak*np.maximum(0,1-abs(motor_v)/(self.voltage*27.3*2*np.pi/60))
            # Conservative: use the motoring envelope also while braking.
            matrices=[J[:,:6].T];lower=list(required[:6]);upper=list(required[:6])
            friction=[];fl=[];fu=[]
            for contact in range(n//3):
                for direction in [(0,0,1),(1,0,-self.friction),(-1,0,-self.friction),(0,1,-self.friction),(0,-1,-self.friction)]:
                    row=np.zeros(n);row[3*contact:3*contact+3]=direction;friction.append(row)
                    fl.append(0 if direction==(0,0,1) else -np.inf);fu.append(np.inf if direction==(0,0,1) else 0)
            matrices.append(np.asarray(friction));lower.extend(fl);upper.extend(fu)
            joint=J[:,self.canonical_v_indices].T;matrices.append(joint)
            joint_required=required[self.canonical_v_indices]
            lower.extend(joint_required-10.5);upper.extend(joint_required+10.5)
            motor= motor_map@joint;target=motor_map@joint_required
            matrices.append(motor);lower.extend(target-envelope);upper.extend(target+envelope)
            solver=osqp.OSQP();solver.setup(P=sp.eye(n,format='csc')*.002,q=np.zeros(n),
                A=sp.csc_matrix(np.vstack(matrices)),l=np.asarray(lower),u=np.asarray(upper),
                verbose=False,eps_abs=1e-4,eps_rel=1e-4,max_iter=3000)
            solution=solve_osqp_compatible(solver)
            feasible=solution.info.status_val in (1,2)
            row=dict(future_s=(index+1)*dt,feasible=bool(feasible),qp_status=solution.info.status,
                predicted_motor_speed_rad_s=float(abs(motor_v).max()),support_points=len(jacobians))
            if feasible:
                torque=target-motor@solution.x
                row.update(max_motor_torque_Nm=float(abs(torque).max()),
                    max_motor_envelope_utilization=float(np.max(abs(torque)/np.maximum(envelope,1e-6))))
            records.append(row)
        return dict(feasible=all(x['feasible'] for x in records),samples=records,
            model='URDF inverse dynamics + friction/contact QP; no future physics rollout',
            measured_hardware_calibration=False)
