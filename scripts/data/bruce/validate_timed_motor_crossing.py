"""Free-base physics rollout of the exact timed motor controller; no robot I/O."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from timed_motor_crossing import ContactGatedMotorCrossing,TimedMotorCrossing,MotorRequestLimiter


def main(a,reuse_env=None):
    if a.initial_native_pose:a.initial_native_pose=Path(a.initial_native_pose)
    from crossing_verified_env import VerifiedCrossingEnv
    from bruce_hardware_frames import motor_state,NATIVE_DH_TO_BEAR,native_jacobian,native_to_urdf
    import bruce_expert as bx
    import pinocchio as pin
    from crossing_contact_estimator import ContactEstimator
    meta=json.loads((a.trajectory.parent/'manifest.json').read_text());cfg=meta['source_config']
    a.out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(1)
    env=reuse_env or VerifiedCrossingEnv(n_envs=1,height=.05,center=.10,thickness=.04,
        body_height=.44,friction=.85,seed=a.seed,max_steps=750,randomize=False,
        motor_realism=True,camera=a.video,render_env_idx=0 if a.video else None,firmware_force=True)
    if not hasattr(env,'timed_nominal_mass'):
        env.timed_nominal_mass=float(env.robot.get_mass().reshape(-1)[0])
    env.robot.set_mass(env.timed_nominal_mass*a.mass_scale)
    env.force_command_groups=4;env.required_hold_steps=350 if a.balance_session else 150
    row=np.asarray(meta['initial_row'],dtype=float)
    if a.initial_native_pose:
        pose=json.loads(a.initial_native_pose.read_text())
        row[6:16]=native_to_urdf(np.asarray(pose['native_DH_joint_position_rad']))
        q0=bx.row_to_pin(row);q0[:3]=0;data=bx._PIN['model'].createData()
        model=bx._PIN['model'];pin.forwardKinematics(model,data,q0);pin.updateFramePlacements(model,data)
        soles=ContactEstimator(model,q0,bx.URDF);feet=[];bottom=[]
        for k,side in enumerate(('r','l')):
            f=data.oMf[model.getFrameId('ankle_pitch_link_'+side)]
            feet.append(f.translation.copy());bottom.append((soles.vertices[k]@f.rotation.T+f.translation)[:,2].min())
        row[:3]=[-np.mean(feet,axis=0)[0],-np.mean(feet,axis=0)[1],-min(bottom)+.0005]
    env.row=row.copy();env.nominal=torch.tensor(row[6:16],device=env.device,dtype=torch.float32)
    env.initial=torch.tensor(np.r_[row[:3],[1.,0,0,0],row[6:16]],device=env.device,dtype=torch.float32)
    if reuse_env is not None:env.scene.reset()
    env.reset(torch.arange(1,device=env.device));env.observe()
    if a.empty_floor:
        env.box.set_pos((3.,0.,.025))
    env.actuators.native_frames=True;env.actuators.response_time_s=a.response_ms*.001
    env.actuators.voltage.fill_(a.voltage)
    transform=NATIVE_DH_TO_BEAR@native_jacobian(row[6:16])
    diagonal=cfg.get('controller_rotor_diagonal',(.00182*np.square(transform).sum(axis=0)).tolist())
    env.robot.set_dofs_armature(np.asarray(diagonal),dofs_idx_local=env.joint_ids)
    if a.motor_noise:
        env.actuators.configure_perturbations(a.seed+20000,a.motor_noise)
        env.actuators.response_time_s*=a.response_ms/10.
    Controller=ContactGatedMotorCrossing if a.contact_gated else TimedMotorCrossing
    ctl=Controller(a.trajectory,imu_kp=a.imu_kp,imu_kd=a.imu_kd,
                           motor_kp=a.motor_kp,motor_kd=a.motor_kd,com_kp=a.com_kp,com_kd=a.com_kd,
                           stance_adaptive=a.stance_adaptive,com_vertical=a.com_vertical)
    if a.initial_native_pose:
        mq,mv=motor_state(row[6:16],np.zeros(10))
        initial=np.r_[ctl.arrays['feedforward_Nm'][0],mq,mv]
        ctl.configure_start(initial,seconds=1.5)
    standby=None;standby_ref=None;standby_force=None
    if (a.initial_native_pose and a.prehold_seconds) or a.balance_session:
        from model_based_crossing import WalkingWBC
        from bear_force_reference import BearForceReference
        standby=WalkingWBC(row,com_weight=5000.,stance_weight=10000.,swing_weight=1000.,
            contact_aware=True,stance_kp=50.,native_frames=True,controller_mass_scale=1.0622272513690774)
        standby.rotor_diagonal=np.asarray(diagonal);standby.persistent_qp=True
        standby_ref=(0,standby.com0.copy(),np.zeros(3),np.zeros(3),standby.feet0.copy(),np.zeros((2,3)),np.zeros((2,3)),[0,1])
        standby_force=BearForceReference(True)
    rng=np.random.default_rng(a.seed+10000)
    limiter=MotorRequestLimiter()
    observer=None;observer_model=None;observer_data=None
    if a.proprio_com:
        observer_model=bx._PIN['model'];q0=bx.row_to_pin(row)
        observer=ContactEstimator(observer_model,q0,bx.URDF);observer_data=observer_model.createData()
        observer_mapping=[(observer_model.joints[j].idx_q,observer_model.joints[j].idx_v,bx._ROW_SLOT[observer_model.names[j]])
                          for j in range(2,observer_model.njoints) if observer_model.names[j] in bx._ROW_SLOT]
    clock=0.;rows=[];drives=[];cpu=[];support_zero=True;last=None;previous_drive=None;activated=False
    return_drive=None;return_ref=None;returned=False
    def controller():
        nonlocal clock,last,previous_drive,activated,return_drive,return_ref,returned
        qp=env.robot.get_qpos()[0].cpu().numpy();vel=env.robot.get_dofs_velocity()[0].cpu().numpy()
        q=qp[7:17];dq=vel[6:16]
        mq,mv=motor_state(q,dq)
        R=Rotation.from_quat(np.r_[qp[4:7],qp[3]]).as_matrix()
        w=env.robot.get_links_ang(links_idx_local=[0])[0,0].cpu().numpy()
        contact=(env.robot.get_links_net_contact_force()[0,env.foot_ids,2]>3).cpu().numpy()
        observed_q=mq+rng.normal(0,.0005*a.imu_noise,10)
        observed_v=mv+rng.normal(0,.006*a.imu_noise,10)
        observed_R=Rotation.from_rotvec(rng.normal(0,.001*a.imu_noise,3)).as_matrix()@R
        observed_w=w+rng.normal(0,.005*a.imu_noise,3)
        com_args={}
        if observer is not None:
            mq_q=observed_q
            from bruce_hardware_frames import NATIVE_BEAR_TO_DH as B,MOTOR_TO_DH_OFFSET as O,native_to_urdf
            oq=native_to_urdf(B@mq_q+O)
            ov=np.linalg.solve(NATIVE_DH_TO_BEAR@native_jacobian(oq),observed_v)
            quat=Rotation.from_matrix(observed_R).as_quat()
            os=observer.update(dict(base_pos=np.zeros(3),base_vel=np.zeros(3),base_quat=np.r_[quat[3],quat[:3]],
                base_ang=observed_w,dof_pos=np.r_[np.zeros(6),oq],dof_vel=np.r_[np.zeros(6),ov],contact=contact),.005)
            oqp=q0.copy();oqp[:3]=os['base_pos'];oqp[3:7]=quat
            ovp=np.zeros(observer_model.nv);ovp[:3]=observed_R.T@os['base_vel'];ovp[3:6]=observed_R.T@observed_w
            for qi,vi,k in observer_mapping:oqp[qi]=oq[k];ovp[vi]=ov[k]
            pin.centerOfMass(observer_model,observer_data,oqp,ovp)
            com_args=dict(com_position=observer_data.com[0].copy(),com_velocity=observer_data.vcom[0].copy())
        start=time.perf_counter_ns()
        motion_clock=max(0.,clock-(a.prehold_seconds if standby is not None else 0.))
        if standby is not None and clock<a.prehold_seconds:
            state=dict(base_pos=qp[:3],base_quat=qp[3:7],base_vel=env.robot.get_links_vel(links_idx_local=[0])[0,0].cpu().numpy(),
                base_ang=w,dof_pos=np.r_[np.zeros(6),q],dof_vel=np.r_[np.zeros(6),dq],contact=contact)
            torque=standby.command(state,standby_ref)
            drive=standby_force.command(state,standby_ref,torque,measured=standby.debug)
            phase=0;error=np.zeros(10)
        else:
            if not activated:
                if standby is not None:
                    if a.balance_session:
                        from motor_balance_handoff import measured_pose_equivalent
                        ctl.configure_start(measured_pose_equivalent(previous_drive,mq,mv),seconds=1.5,feedback_ramp_s=1.5)
                    else:ctl.configure_start(previous_drive,seconds=1.5)
                activated=True
            drive=ctl.command(motion_clock,observed_q,observed_v,observed_R,observed_w,contact,**com_args)
            phase=ctl.debug['phase'];error=ctl.debug['motor_error_rad']
            if a.balance_session and motion_clock>=ctl.duration and contact.all():
                from motor_balance_handoff import blend_total_torque,smoothstep
                state=dict(base_pos=qp[:3],base_quat=qp[3:7],base_vel=env.robot.get_links_vel(links_idx_local=[0])[0,0].cpu().numpy(),
                    base_ang=w,dof_pos=np.r_[np.zeros(6),q],dof_vel=np.r_[np.zeros(6),dq],contact=contact)
                if return_ref is None:
                    # Refresh foot anchors and support-center reference at the
                    # actual landing location, not the old standing location.
                    feet=[]
                    qp_pin=bx.row_to_pin(row);qp_pin[:3]=qp[:3];qp_pin[3:7]=np.r_[qp[4:7],qp[3]]
                    for j in range(2,bx._PIN['model'].njoints):
                        name=bx._PIN['model'].names[j]
                        if name in bx._ROW_SLOT:qp_pin[bx._PIN['model'].joints[j].idx_q]=q[bx._ROW_SLOT[name]]
                    data=bx._PIN['model'].createData();pin.forwardKinematics(bx._PIN['model'],data,qp_pin);pin.updateFramePlacements(bx._PIN['model'],data)
                    feet=np.array([data.oMf[bx._PIN['model'].getFrameId('ankle_pitch_link_'+side)].translation.copy() for side in ('r','l')])
                    com=feet.mean(axis=0)+(standby.com0-standby.feet0.mean(axis=0))
                    return_ref=(0,com,np.zeros(3),np.zeros(3),feet,np.zeros((2,3)),np.zeros((2,3)),[0,1])
                    return_drive=drive.copy()
                torque=standby.command(state,return_ref)
                native_drive=standby_force.command(state,return_ref,torque,measured=standby.debug)
                weight=smoothstep(motion_clock-ctl.duration,1.)
                drive=blend_total_torque(return_drive,native_drive,mq,mv,weight)
                if weight>=1:drive=native_drive;returned=True
                phase=0
        drive=limiter.command(drive,mq,mv,a.voltage,.005)
        previous_drive=drive.copy()
        cpu.append((time.perf_counter_ns()-start)*1e-6)
        env.force_command=torch.tensor(drive,device=env.device,dtype=torch.float32)[None]
        env.phase.fill_(phase)
        tilt=float(np.degrees(np.arccos(np.clip(R[2,2],-1,1))))
        rows.append(np.r_[clock,phase,tilt,qp[:3],mq,mv,contact,error])
        drives.append(drive.copy());last=dict(tilt=tilt,contacts=contact.tolist(),position=qp[:3].tolist())
        clock+=.005
        return torch.zeros((1,10),device=env.device)
    env.external_torque_controller=controller
    if a.video:env.camera.start_recording(save_to_filename=str(a.out/'execution.mp4'),fps=50)
    success=False;reason='time_limit';maximum_tilt=0.;started=time.monotonic();events=[];controller_error=None
    try:
        for i in range(int(np.ceil((ctl.duration+(6. if a.balance_session else 3.)+(a.prehold_seconds if standby is not None else 0.))/.02))):
            if a.video:env.camera.render(force_render=True)
            _,_,done,info=env.step(torch.zeros_like(env.action))
            maximum_tilt=max(maximum_tilt,max(r[2] for r in rows[-4:]))
            support_zero &= bool(torch.max(abs(env.last['root_control_force']))<1e-10)
            if done.any():
                success=bool(env.last['success'][0]);reason='terminal';break
            if maximum_tilt>20:reason='tilt_over20';break
    except ValueError as exc:
        controller_error=repr(exc);reason='controller_guard'
        if not str(exc).startswith(('Measured motor','Target motor','Voltage outside','Control cycle','Motor current-duration')):
            reason='internal_error';raise
    finally:
        if a.video:env.camera.stop_recording()
        np.savez_compressed(a.out/'trace.npz',state=np.asarray(rows),requested_drive=np.asarray(drives))
        termination={}
        for key in ('outcome','actuator_operating_guard_fault','obstacle_contact','obstacle_contact_links',
                    'motor_current_peak','motor_velocity_substeps','foot_bounds','success'):
            if key in env.last:
                val=env.last[key].detach().cpu().numpy()
                termination[key]=(np.max(abs(val),axis=(0,1,2)).tolist() if key=='motor_velocity_substeps' else val.tolist())
        result=dict(method='timed_motor_reference_with_encoder_IMU_feedback',
            uses_walking_velocity_command=False,hardware_io=False,hardware_actuated=False,
            success=success,reason=reason,time_s=clock,max_tilt_deg=maximum_tilt,
            root_support_force_zero=support_zero,parameters={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
            cpu_ms=dict(zip(('p50','p95','max'),np.percentile(cpu,[50,95,100]).tolist())),
            wall_s=time.monotonic()-started,last_state=last,termination=termination,
            motor_request_clipped_ticks=limiter.clipped,
            native_model_balance_returned=returned,
            controller_error=controller_error,
            scope='Free-base physical rollout with motor envelopes/response; no hardware qualification')
        (a.out/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
    return env


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--trajectory',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--imu-kp',type=float,default=8.);p.add_argument('--imu-kd',type=float,default=1.)
    p.add_argument('--motor-kp',type=float,default=0.);p.add_argument('--motor-kd',type=float,default=0.)
    p.add_argument('--com-kp',type=float,default=0.);p.add_argument('--com-kd',type=float,default=0.)
    p.add_argument('--response-ms',type=float,default=10.);p.add_argument('--mass-scale',type=float,default=1.0622272513690774)
    p.add_argument('--motor-noise',type=float,default=1.);p.add_argument('--imu-noise',type=float,default=.3)
    p.add_argument('--seed',type=int,default=8002);p.add_argument('--initial-native-pose',type=Path)
    p.add_argument('--prehold-seconds',type=float,default=2.)
    p.add_argument('--empty-floor',action='store_true')
    p.add_argument('--contact-gated',action='store_true')
    p.add_argument('--proprio-com',action='store_true')
    p.add_argument('--stance-adaptive',action='store_true');p.add_argument('--com-vertical',action='store_true')
    p.add_argument('--video',action='store_true');p.add_argument('--cases',type=Path)
    p.add_argument('--balance-session',action='store_true',help='Approximate native WBC pre/post balance with the model WBC; not the real native SDK/estimator')
    p.add_argument('--voltage',type=float,default=16.2)
    args=p.parse_args()
    if args.cases:
        cases=json.loads(args.cases.read_text());env=None
        for i,case in enumerate(cases):
            values=dict(vars(args));values.update(case)
            values['out']=args.out/str(case.get('name',i));values.pop('name',None)
            env=main(argparse.Namespace(**values),env)
    else:main(args)
