"""Build a continuous motor reference from an actual successful physics trace.

Never attaches robot memory, opens a serial device, or sends any commands.
"""
import argparse,hashlib,json
from pathlib import Path
import h5py
import numpy as np
import pinocchio as pin
from scipy.spatial.transform import Rotation
from bruce_hardware_frames import motor_state,native_jacobian,NATIVE_DH_TO_BEAR


def build(source,out,initial_pose=None):
    cfg=json.loads((source/'config.json').read_text())
    result=json.loads((source/'result.json').read_text())
    if not result.get('strict_success'):
        raise ValueError('Source is not a strict successful free-base episode')
    states=[];requests=[];references=[]
    files=sorted((source/'traces').glob('*.h5'))
    for file in files:
        with h5py.File(file) as h:
            if np.max(np.abs(h['root_control_force'][:]))>1e-10:
                raise ValueError('Source contains root support forces')
            states.append(h['controller_state_substeps'][:,0].reshape(-1,33))
            # The drive actually accepted by the simulated plant includes
            # the recorded command queue. Using the earlier host request
            # would move its feedforward ahead of the physical motion.
            requests.append(h['drive_command_substeps'][:,0].reshape(-1,30))
            references.append(h['controller_reference_substeps'][:,0].reshape(-1,30))
    state=np.concatenate(states).astype(float);request=np.concatenate(requests).astype(float)
    reference=np.concatenate(references).astype(float);n=len(state)
    motor=np.array([np.r_[motor_state(s[7:17],s[23:33])] for s in state])
    q,v=motor[:,:10],motor[:,10:]
    # Replace discontinuous measured-stance/IK goal switches with continuous
    # recorded motion. Preserve the original total servo input ON the saved
    # reference, rather than silently dropping its local servo contribution.
    ff=request[:,:10]+.35*(10*(request[:,10:20]-q)+(request[:,20:]-v))
    import bruce_expert as bx
    bx.URDF=str(Path(__file__).resolve().parents[3]/'BRUCE-OP-main/Simulation/models/bruce/urdf/bruce_no_arms.urdf')
    if not Path(bx.URDF).exists():raise FileNotFoundError(bx.URDF)
    bx._PIN['model']=None
    row=np.zeros(22);row[:3]=state[0,:3];row[6:16]=state[0,7:17]
    bx.row_to_pin(row);model=bx._PIN['model'];data=model.createData()
    frames=[model.getFrameId('ankle_pitch_link_'+s) for s in ('r','l')]
    mappings=sorted([(model.joints[i].idx_q,model.joints[i].idx_v,bx._ROW_SLOT[model.names[i]])
                     for i in range(2,model.njoints) if model.names[i] in bx._ROW_SLOT],key=lambda x:x[2])
    if initial_pose is not None:
        from bruce_hardware_frames import native_to_urdf
        from bear_force_reference import legIK_ankle
        from crossing_contact_estimator import ContactEstimator
        initial=row.copy();initial[:3]=0
        initial[6:16]=native_to_urdf(json.loads(initial_pose.read_text())['native_DH_joint_position_rad'])
        iq=bx.row_to_pin(initial);pin.forwardKinematics(model,data,iq);pin.updateFramePlacements(model,data)
        soles=ContactEstimator(model,iq,bx.URDF)
        bottom=[(soles.vertices[k]@data.oMf[f].rotation.T+data.oMf[f].translation)[:,2].min() for k,f in enumerate(frames)]
        points=np.array([data.oMf[f].translation.copy() for f in frames])
        initial[:3]=[-points[:,0].mean(),-points[:,1].mean(),-min(bottom)+.0005]
        iq=bx.row_to_pin(initial);pin.forwardKinematics(model,data,iq);pin.updateFramePlacements(model,data)
        actual_feet=np.array([data.oMf[f].translation.copy() for f in frames])
        actual_R=np.array([data.oMf[f].rotation.copy() for f in frames])
        source0=bx.row_to_pin(row);pin.forwardKinematics(model,data,source0);pin.updateFramePlacements(model,data)
        feet0=np.array([data.oMf[f].translation.copy() for f in frames])
        R0=np.array([data.oMf[f].rotation.copy() for f in frames])
        delta=actual_feet-feet0;ratio=(actual_feet[1,1]-actual_feet[0,1])/(feet0[1,1]-feet0[0,1])
        mid0=feet0.mean(axis=0);mid1=actual_feet.mean(axis=0)
        base0=state[0,:3].copy();base0[1]=mid1[1]+(base0[1]-mid0[1])*ratio
        base0[0]+=mid1[0]-mid0[0]
        extra=initial[:3]-base0
        retargeted=state.copy()
        for j,s in enumerate(state):
            qp=bx.row_to_pin(row);qp[:3]=s[:3];qp[3:7]=np.r_[s[4:7],s[3]]
            for qi,vi,k in mappings:qp[qi]=s[7+k]
            pin.forwardKinematics(model,data,qp);pin.updateFramePlacements(model,data)
            feet=[data.oMf[f].translation.copy()+delta[k] for k,f in enumerate(frames)]
            foot_R=[actual_R[k]@R0[k].T@data.oMf[f].rotation for k,f in enumerate(frames)]
            u=np.clip(j*.005/2.,0.,1.);h=1-10*u**3+15*u**4-6*u**5
            base=s[:3].copy();base[0]+=mid1[0]-mid0[0];base[1]=mid1[1]+(base[1]-mid0[1])*ratio
            base+=extra*np.array([1.,1.,h]);Rb=Rotation.from_quat(np.r_[s[4:7],s[3]]).as_matrix()
            native=np.zeros(10)
            for k,sign in enumerate((1.,-1.)):
                native[5*k:5*k+5]=legIK_ankle(Rb.T@(feet[k]-base),Rb.T@foot_R[k][:,1],sign)
            retargeted[j,:3]=base;retargeted[j,7:17]=native_to_urdf(native)
        retargeted[:,17:20]=np.gradient(retargeted[:,:3],.005,axis=0)
        retargeted[:,23:33]=np.gradient(retargeted[:,7:17],.005,axis=0)
        state=retargeted
        motor=np.array([np.r_[motor_state(s[7:17],s[23:33])] for s in state])
        q,v=motor[:,:10],motor[:,10:]
        # Initial row now describes the actual-start retargeted reference.
        row[:3]=state[0,:3];row[6:16]=state[0,7:17]
    maps=[];relative_jacobians=[];relative_rotation_jacobians=[];vertical_maps=[];reference_com=[]
    for s in state:
        qp=bx.row_to_pin(row);qp[:3]=s[:3];qp[3:7]=np.r_[s[4:7],s[3]]
        for iq,iv,j in mappings:qp[iq]=s[7+j]
        pin.computeJointJacobians(model,data,qp);pin.updateFramePlacements(model,data)
        com=pin.centerOfMass(model,data,qp).copy()
        reference_com.append(com.copy())
        Jcom=pin.jacobianCenterOfMass(model,data,qp).copy()
        vm=NATIVE_DH_TO_BEAR@native_jacobian(s[7:17])
        # URDF joint torque -> BEAR motor torque, by virtual work.
        tm=np.linalg.inv(vm).T
        sides=[];relative=[];relative_rotation=[];vertical=[]
        for k,frame in enumerate(frames):
            J=pin.getFrameJacobian(model,data,frame,pin.LOCAL_WORLD_ALIGNED)
            angular=np.column_stack([J[3:,iv] for iq,iv,j in mappings])
            sides.append(-tm@angular.T)
            linear=np.column_stack([Jcom[:,iv]-J[:3,iv] for iq,iv,j in mappings])
            relative.append(linear@np.linalg.inv(vm))
            relative_rotation.append(-pin.skew(com-data.oMf[frame].translation))
            linear_foot=np.column_stack([J[:3,iv] for iq,iv,j in mappings])@np.linalg.inv(vm)
            angular_motor=angular@np.linalg.inv(vm)
            selection=slice(5*k,5*k+5)
            matrix=np.vstack([linear_foot[:,selection],.1*angular_motor[:,selection]])
            descent=np.zeros(10);descent[selection]=np.linalg.lstsq(matrix,np.array([0.,0.,-1.,0.,0.,0.]),rcond=1e-6)[0]
            vertical.append(descent)
        maps.append(sides)
        relative_jacobians.append(relative);relative_rotation_jacobians.append(relative_rotation)
        vertical_maps.append(vertical)
    out.mkdir(parents=True,exist_ok=False)
    if initial_pose is not None:
        # Recompute the nominal support torques for the retargeted geometry.
        # Reusing the old stance torque at a different knee/ankle posture
        # would leave gravity uncompensated during the startup transition.
        from model_based_crossing import WalkingWBC
        wbc=WalkingWBC(row,com_weight=5000.,swing_weight=1000.,stance_weight=10000.,
            contact_aware=True,stance_kp=50.,native_frames=True,controller_mass_scale=1.0622272513690774)
        wbc.persistent_qp=True
        wbc.rotor_diagonal=.00182*np.square(NATIVE_DH_TO_BEAR@native_jacobian(state[0,7:17])).sum(axis=0)
        coms=[];foots=[]
        for s in state:
            qp=bx.row_to_pin(row);qp[:3]=s[:3];qp[3:7]=np.r_[s[4:7],s[3]]
            for qi,vi,k in mappings:qp[qi]=s[7+k]
            pin.forwardKinematics(model,data,qp);pin.updateFramePlacements(model,data)
            coms.append(pin.centerOfMass(model,data,qp).copy())
            foots.append([data.oMf[f].translation.copy() for f in frames])
        coms=np.asarray(coms);foots=np.asarray(foots)
        cv=np.gradient(coms,.005,axis=0);ca=np.gradient(cv,.005,axis=0)
        fv=np.gradient(foots,.005,axis=0);fa=np.gradient(fv,.005,axis=0)
        for j,s in enumerate(state):
            contact=reference[j,-2:].astype(bool)
            ref=(int(reference[j,0]),coms[j],cv[j],ca[j],foots[j],fv[j],fa[j],np.flatnonzero(contact).tolist())
            feedback=dict(base_pos=s[:3],base_quat=s[3:7],base_vel=s[17:20],base_ang=s[20:23],
                dof_pos=np.r_[np.zeros(6),s[7:17]],dof_vel=np.r_[np.zeros(6),s[23:33]],contact=contact)
            torque=wbc.command(feedback,ref)
            ff[j]=np.linalg.solve((NATIVE_DH_TO_BEAR@native_jacobian(s[7:17])).T,torque)
        print('Retargeted inverse dynamics complete',flush=True)
    values=dict(time_s=np.arange(n)*.005,position_rad=q,velocity_rad_s=v,
                feedforward_Nm=ff,body_quat_xyzw=np.c_[state[:,4:7],state[:,3]],
                body_omega=state[:,20:23],motor_moment_map=np.asarray(maps),phase=reference[:,0],
                stance=reference[:,-2:].astype(bool),relative_com_motor_J=np.asarray(relative_jacobians),
                relative_com_rotation_J=np.asarray(relative_rotation_jacobians),
                touchdown_motor_per_m=np.asarray(vertical_maps),
                reference_com=np.asarray(reference_com),reference_com_velocity=np.gradient(np.asarray(reference_com),.005,axis=0),
                source_state=state,original_applied_drive_command=request,reference=reference)
    np.savez_compressed(out/'trajectory.npz',**values)
    columns=np.c_[values['time_s'],values['phase'],q,v,ff,ff/.35]
    names=['time_s','phase']+[f'motor_{j}_{name}' for name in ('position_rad','velocity_rad_s','feedforward_Nm','feedforward_Iq_A') for j in range(1,11)]
    np.savetxt(out/'motor_trajectory.csv',columns,delimiter=',',header=','.join(names),comments='',fmt='%.12g')
    initial=np.zeros(22);initial[:3]=state[0,:3];initial[6:16]=state[0,7:17]
    meta=dict(source=str(source.resolve()),source_config=cfg,samples=n,period_s=.005,
              initial_row=initial.tolist(),duration_s=float(values['time_s'][-1]),
              source_strict_success=True,source_root_support_force_zero=True,
              method='Timed actual motor motion plus equivalent force-mode feedforward and encoder/IMU feedback',
              uses_walking_velocity_command=False,robot_io=False,hardware_qualified=False,
              retarget_initial_pose=str(initial_pose.resolve()) if initial_pose else None,
              retarget_scope='Preserve initial foot anchors and orientations; solve ankle IK for the complete timed body/foot path' if initial_pose else None,
              feedforward_recomputed_for_retarget=bool(initial_pose),
              max_adjacent_position_step_rad=float(abs(np.diff(q,axis=0)).max()),
              max_motor_velocity_rad_s=np.max(abs(v),axis=0).tolist(),
              feedforward_warning='Total reference servo input in Nm, not measured applied torque or continuous thermal rating',
              trajectory_sha256=hashlib.sha256((out/'trajectory.npz').read_bytes()).hexdigest())
    (out/'manifest.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({k:v for k,v in meta.items() if k!='source_config'},ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--initial-native-pose',type=Path)
    a=p.parse_args();build(a.source,a.out,a.initial_native_pose)
