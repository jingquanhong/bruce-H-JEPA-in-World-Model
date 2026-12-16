"""Physics-check saved native WBC and crossing tasks. No robot I/O.

Obstacle dimensions are explicit: width along Y, depth along X, height along Z.
Stand/probe completion is never labeled as autonomous obstacle success.
"""

from tools.project_paths import relocate as relocate_recorded_paths
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[name]='1'
import argparse,json,time,hashlib,shutil
from pathlib import Path
import numpy as np
import torch
from crossing_verified_env import VerifiedCrossingEnv
from model_based_crossing import CrossingPlan,CaptureLanding
from native_wbc_private import NativeWBCPrivate
from native_crossing_feedback import corrected_com_velocity,QuasistaticCrossingPlan,TerminalBalanceReference
from native_dcm_landing import DCMLanding


def Rotation_from_wxyz(quaternion):
    from scipy.spatial.transform import Rotation
    return Rotation.from_quat(np.r_[quaternion[1:],quaternion[0]])


def continuous_sample(plan,t):
    ref=plan.sample(t)
    if not hasattr(plan,'solution'):return ref
    u=np.clip(t/plan.dt,0,plan.N);i=min(int(u),plan.N-1);s=u-i
    for k in range(2):
        x=plan.solution[k]
        ref[1][k]=(1-s)*x[i]+s*x[i+1]
        ref[2][k]=(1-s)*x[plan.N+1+i]+s*x[plan.N+2+i]
    return ref


def anchors_from_est(est):
    return np.array([est[k+'_ankle_position'] for k in ('right','left')])


def main(a):
    true_geometry=dict(height=a.height,depth=a.depth,near=a.near,offset=a.obstacle_offset)
    if not (a.height>0 and a.depth>0 and a.near>0 and a.transfer>0 and a.swing>0 and a.middle>=0
            and 0<=a.x_delay<.45 and 0<=a.feedback<=2 and 0<=a.capture<=2
            and a.command_delay_ms>=0 and a.motor_response_ms>0 and 12<=a.battery_voltage<=16.8):
        raise ValueError('Invalid geometry, positive phase duration, or bounded feedback setting')
    os.environ['BRUCE_SIM_BACKEND']=a.backend
    os.environ['BRUCE_STATIONARY_HIP_YAW_HOLD']='1'
    os.environ['BRUCE_STATIONARY_ATTITUDE_SCALE']='.5'
    os.environ['BRUCE_SUPPORTED_TRANSLATION_TRACKING']='1'
    a.out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(1)
    paths=tuple(Path(__file__).with_name(name) for name in
        ('run_native_reference_sim.py','crossing_verified_env.py','koala_actuator.py','qualification.py','bruce_expert.py',
         'native_crossing_tasks.py','native_lift_wait.py','native_contact_constraints.py','native_stance_yaw.py','model_based_crossing.py','native_crossing_feedback.py','native_dcm_landing.py',
         'native_wbc_private.py','native_swing_velocity.py','native_coordinate_kernels.py','native_sensor_estimator.py','native_sim_sensors.py',
         'native_contact_sensor_estimator.py','crossing_contact_estimator.py',
         'native_stationary_imu_calibration.py',
         'native_support_dynamics.py',
         'native_rolling_sensor_estimator.py',
         'hardware_condition_profile.py',
         'crossing_anchored_estimator.py','crossing_inertial_estimator.py',
         'bruce_hardware_frames.py','check_native_crossing_reference.py')) + (
         a.repo/'Play/Walking/low_level.py',a.repo/'Startups/run_estimation.py',
         a.repo/'Library/STATE_ESTIMATION/BRUCE_ESTIMATION_KF_AOT.py',
         a.repo/'Library/STATE_ESTIMATION/BRUCE_ORIENTATION_AOT.py',a.fixture)
    if a.sole_geometry:paths=paths+(a.sole_geometry,)
    if a.initial_native_angles:paths=paths+(a.initial_native_angles,)
    if getattr(a,'obstacle_spec',None):paths=paths+(a.obstacle_spec,Path(__file__).with_name('obstacle_shapes.py'))
    if getattr(a,'geometry_source','provided')=='depth':paths=paths+(Path(__file__).with_name('depth_obstacle_map.py'),)
    if getattr(a,'hjepa_checkpoint',None):paths=paths+(Path(__file__).with_name('hjepa_online_clearance.py'),)
    if getattr(a,'hjepa_controller','clearance')=='predictive':
        paths=paths+tuple(Path(__file__).with_name(name) for name in
            ('hjepa_predictive_supervisor.py','hjepa_predictive_feedback.py','hjepa_geometry_cost.py'))
    if getattr(a,'depth_self_mask',False):paths=paths+(Path(__file__).with_name('depth_robot_mask.py'),)
    if getattr(a,'physics_engine','genesis')=='mujoco':paths=paths+(Path(__file__).with_name('mujoco_crossing_env.py'),)
    if getattr(a,'hjepa_dynamics_screen',False):paths=paths+(Path(__file__).with_name('predictive_dynamics_screen.py'),)
    if getattr(a,'motion_aware_imu',False):paths=paths+(Path(__file__).with_name('imu_motion_gate.py'),)
    if getattr(a,'strategy','cross')=='bypass':paths=paths+(Path(__file__).with_name('multistrategy_tasks.py'),)
    if getattr(a,'hjepa_proposal',None):paths=paths+(Path(__file__).with_name('hjepa_proposal.py'),a.hjepa_proposal)
    if getattr(a,'hjepa_execution_mode','continuous')=='option' or getattr(a,'hjepa_outcome_probe',None):
        paths=paths+(Path(__file__).with_name('hjepa_option_outcome.py'),)
    if getattr(a,'hjepa_outcome_probe',None):paths=paths+(a.hjepa_outcome_probe,)
    if getattr(a,'hjepa_coarse_horizon',.24)==.96 and getattr(a,'hjepa_checkpoint',None):
        decoder=a.hjepa_checkpoint.parent/'hierarchy_state_decoders.pt'
        if decoder.exists():paths=paths+(decoder,)
    source_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    snapshot=a.out/'source_snapshot';snapshot.mkdir()
    for p in paths:shutil.copyfile(p,snapshot/p.name)
    (a.out/'arguments.json').write_text(json.dumps({k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},indent=2)+'\n')
    fixture=relocate_recorded_paths(json.loads(a.fixture.read_text()))
    if a.initial_native_angles:
        native_initial=np.asarray(relocate_recorded_paths(json.loads(a.initial_native_angles.read_text()))['native_joint_positions'])
        if native_initial.shape!=(10,) or not np.isfinite(native_initial).all():raise ValueError('Invalid native initial pose')
        fixture['LEG_STATE']['joint_positions']=native_initial.tolist()
    obstacle_spec=relocate_recorded_paths(json.loads(a.obstacle_spec.read_text())) if getattr(a,'obstacle_spec',None) else None
    env_class=VerifiedCrossingEnv
    if getattr(a,'physics_engine','genesis')=='mujoco':
        from mujoco_crossing_env import MujocoCrossingEnv
        env_class=MujocoCrossingEnv
    env=env_class(n_envs=1,height=a.height,center=a.near+a.depth/2+a.obstacle_offset,thickness=a.depth,
        body_height=.42,friction=a.friction,seed=a.seed,max_steps=max(900,round(a.duration/.02)+1),randomize=False,
        lateral_workspace=getattr(a,'lateral_workspace',.24),
        motor_realism=True,camera=a.video,render_env_idx=0 if a.video else None,firmware_force=True,
        obstacle_spec=obstacle_spec,obstacle_asset_dir=a.out/'obstacle_assets' if obstacle_spec or getattr(a,'physics_engine','genesis')=='mujoco' else None)
    env.force_command_groups=10;env.required_hold_steps=150
    import pinocchio as pin
    import bruce_expert as bx
    from bruce_hardware_frames import native_to_urdf,NATIVE_DH_TO_BEAR,native_jacobian
    from crossing_contact_estimator import ContactEstimator
    calibrated=np.zeros(22);calibrated[6:16]=native_to_urdf(fixture['LEG_STATE']['joint_positions'])
    q0=bx.row_to_pin(calibrated);model=bx._PIN['model'];data=model.createData()
    pin.forwardKinematics(model,data,q0);pin.updateFramePlacements(model,data)
    soles=ContactEstimator(model,q0,bx.URDF);feet=[];bottom=[]
    for k,side in enumerate(('r','l')):
        frame=data.oMf[model.getFrameId('ankle_pitch_link_'+side)]
        feet.append(frame.translation.copy());bottom.append((soles.vertices[k]@frame.rotation.T+frame.translation)[:,2].min())
    feet=np.array(feet);calibrated[:3]=[-feet[:,0].mean(),-feet[:,1].mean(),-min(bottom)+.0005]
    env.row=calibrated;env.nominal=torch.tensor(calibrated[6:16],device=env.device,dtype=torch.float32)
    env.initial=torch.tensor(np.r_[calibrated[:3],[1.,0,0,0],calibrated[6:16]],device=env.device,dtype=torch.float32)
    env.reset(torch.arange(1,device=env.device));env.observe()
    env.actuators.native_frames=True;env.actuators.response_time_s=a.motor_response_ms*.001
    env.actuators.voltage.fill_(a.battery_voltage)
    # Hold the measured initial joint angles while a delayed first command is
    # in transit. This is actuator PD initialization, not an external support.
    from bruce_hardware_frames import motor_state
    motor_q,_=motor_state(calibrated[6:16],np.zeros(10))
    env.force_command=torch.tensor(np.r_[np.zeros(10),motor_q,np.zeros(10)],device=env.device,dtype=torch.float32)[None]
    nominal_mass=float(env.robot.get_links_mass().sum())
    if a.mass_scale!=1.:env.robot.set_mass(nominal_mass*a.mass_scale)
    perturbations=env.actuators.configure_perturbations(a.seed+111,a.motor_noise) if a.motor_noise else {}
    rng=np.random.default_rng(a.seed+222)
    encoder_bias=rng.normal(0,.0003*a.sensor_noise,10)
    gyro_bias=rng.normal(0,.003*a.sensor_noise,3)
    transform=NATIVE_DH_TO_BEAR@native_jacobian(calibrated[6:16])
    env.robot.set_dofs_armature(.00182*np.square(transform).sum(axis=0),dofs_idx_local=env.joint_ids)
    ctl=NativeWBCPrivate(a.repo.resolve(),fixture,contact_aware=a.contact_aware_wbc,stance_pitch_weight=a.stance_pitch_weight,stance_yaw_constraint=a.stance_yaw_constraint,stance_yaw_preparation_only=a.stance_yaw_preparation_only,restore_unloaded=getattr(a,'restore_unloaded_foot',False))
    ctl.consistent_swing_velocity=a.consistent_swing_velocity
    ctl.stance_yaw_zero_ff=a.stance_yaw_zero_ff
    self_masker=None
    if getattr(a,'depth_self_mask',False):
        from depth_robot_mask import RobotSelfMask
        joint_names=[n for n,i in sorted(bx._ROW_SLOT.items(),key=lambda item:item[1]) if i<10]
        self_masker=RobotSelfMask(bx.URDF,joint_names)
    observer=None;sensors=None;sensor_packets=[];estimation_errors=[];work_times=[];pending_commands=[]
    motion_gate=None
    if getattr(a,'motion_aware_imu',False):
        from imu_motion_gate import SensorMotionGate
        motion_gate=SensorMotionGate()
    if a.state_source!='truth':
        from native_sensor_estimator import NativeSensorEstimator
        from native_sim_sensors import NativeSimSensors
        import Library.ROBOT_MODEL.BRUCE_kinematics as kin
        observer_class=NativeSensorEstimator
        extra={}
        if a.state_source=='native-contact':
            from native_contact_sensor_estimator import NativeContactSensorEstimator
            observer_class=NativeContactSensorEstimator;extra['velocity_tau_s']=a.contact_velocity_tau
        elif a.state_source=='native-rolling':
            if a.sole_geometry is None:raise ValueError('Native rolling estimator requires exported --sole-geometry')
            from native_rolling_sensor_estimator import NativeRollingSensorEstimator
            observer_class=NativeRollingSensorEstimator
            extra.update(velocity_tau_s=a.contact_velocity_tau,geometry=a.sole_geometry)
        observer=observer_class(a.repo,kin,contact_point=a.kf_contact_point,
            moving_orientation_gain=a.moving_orientation_gain,velocity_lead=a.velocity_lead,
            imu_calibrate=a.imu_calibrate,velocity_smoothing_tau=a.velocity_smoothing_tau,**extra)
        # URDF ankle local X points through the sole, rather than forward.
        initial_fk=kin.legFK(*fixture['LEG_STATE']['joint_positions'], *np.zeros(10))
        foot_frame_rotations=[initial_fk[14+17*k].T @ data.oMf[model.getFrameId('ankle_pitch_link_'+side)].rotation
                              for k,side in enumerate(('r','l'))]
        sensors=NativeSimSensors(a.seed,a.sensor_noise,a.imu_replay,not a.no_velocity_filter,
                                 foot_frame_rotations=foot_frame_rotations,contact_profile=getattr(a,'sensor_contact_profile','strict3N'))
    print('PHYSICS_READY',a.mode,flush=True)
    clock=0.;baseplan={k:np.asarray(v,dtype=float) for k,v in fixture['PLANNER_COMMAND'].items()}
    baseplan['body_rot_matrix']=np.eye(3);baseplan['phase']=np.zeros(1);baseplan['mode']=np.zeros(1)
    plan=None;landing=None;rows=[];drives=[];tasks=[];qp_status=[];physics=[];feedback=[];gates=[];collision_links=set();last_est=None;warm=True;started=time.monotonic();reference_origin=None
    plan_clock=0.;gate_wait=0.;gate_passed=set();gate_fault=False;terminal=None;truth_rows=[];observed_rows=[]
    actual_torques=[];torque_envelopes=[];foot_bounds=[];next_qpos=[];contact_force_diagnostics=[]
    shared_tasks=None;hjepa_supervisor=None;current_rgb=None;current_depth=None;perceived_map=None;perception_record=None
    if a.task_controller=='shared':
        from native_crossing_tasks import NativeCrossingTasks
        task_type=NativeCrossingTasks
        if getattr(a,'strategy','cross')=='bypass':
            from multistrategy_tasks import BypassTasks
            task_type=BypassTasks
        shared_tasks=task_type(a,baseplan,clamp_contact_prediction=not a.allow_prediction_contact_bypass)
    if getattr(a,'hjepa_checkpoint',None):
        if shared_tasks is None or a.state_source!='native-rolling' or not a.video:
            raise ValueError('H-JEPA simulation requires shared tasks, causal rolling estimator and current RGB')
        if getattr(a,'hjepa_controller','clearance')=='predictive':
            from hjepa_predictive_supervisor import PredictiveSupervisor
            hjepa_supervisor=PredictiveSupervisor(a.hjepa_checkpoint,a.hjepa_experiment,a.out,
                dict(height=a.height,depth=a.depth,near=a.near),ctl.estimate,a)
        else:
            from hjepa_online_clearance import OnlineClearanceSupervisor
            hjepa_supervisor=OnlineClearanceSupervisor(a.hjepa_checkpoint,a.hjepa_experiment,a.out,
                dict(height=a.height,depth=a.depth,near=a.near))
    def state():
        qp=env.robot.get_qpos()[0].cpu().numpy().copy()
        s=dict(base_pos=qp[:3].copy(),base_quat=qp[3:7].copy(),base_vel=env.robot.get_vel()[0].cpu().numpy().copy(),
            base_ang=env.robot.get_ang()[0].cpu().numpy().copy(),dof_pos=env.robot.get_dofs_position()[0].cpu().numpy().copy(),
            dof_vel=env.robot.get_dofs_velocity()[0].cpu().numpy().copy(),
            contact=(env.robot.get_links_net_contact_force()[0,env.foot_ids,2]>3.).cpu().numpy().copy())
        truth_rows.append(np.r_[clock,s['base_pos'],s['base_quat'],s['base_vel'],s['base_ang'],
            s['dof_pos'][6:16],s['dof_vel'][6:16],s['contact']])
        if observer is not None:
            packet=sensors.observe(s,clock,
                env.robot.get_links_pos(links_idx_local=env.foot_ids)[0].cpu().numpy(),
                env.robot.get_links_quat(links_idx_local=env.foot_ids)[0].cpu().numpy(),
                soles.vertices,s['contact'],
                foot_normal_force=env.robot.get_links_net_contact_force()[0,env.foot_ids,2].cpu().numpy())
            sensor_packets.append(np.r_[clock,packet['joint_positions'],packet['joint_velocities'],
                packet['imu_ang_rate'],packet['imu_acceleration'],packet['foot_switches']])
            planned_motion=plan is not None
            if motion_gate is not None and shared_tasks is not None:
                planned_motion|=not getattr(shared_tasks,'hold_ready',True)
            moving=planned_motion if motion_gate is None else motion_gate.moving(packet,planned_motion=planned_motion)
            estimated=observer.update(packet,moving=moving)
            estimation_errors.append(np.r_[clock,estimated['base_pos']-s['base_pos'],
                estimated['base_vel']-s['base_vel'],
                (Rotation_from_wxyz(estimated['base_quat']).inv()*Rotation_from_wxyz(s['base_quat'])).as_rotvec()])
            return estimated
        if a.sensor_noise:
            from scipy.spatial.transform import Rotation
            level=a.sensor_noise
            s['dof_pos'][6:16]+=encoder_bias+rng.normal(0,.0005*level,10)
            s['dof_vel'][6:16]+=rng.normal(0,.005*level,10)
            s['base_pos']+=rng.normal(0,.0005*level,3)
            s['base_vel']+=rng.normal(0,.002*level,3)
            s['base_ang']+=gyro_bias+rng.normal(0,.01*level,3)
            q=(Rotation.from_rotvec(rng.normal(0,.001*level,3))*Rotation.from_quat(np.r_[s['base_quat'][1:],s['base_quat'][0]])).as_quat()
            s['base_quat']=np.r_[q[3],q[:3]]
        return s
    def callback():
        nonlocal clock,baseplan,plan,landing,last_est,warm,reference_origin,plan_clock,gate_wait,gate_fault,terminal,gates
        nonlocal perceived_map,perception_record
        work_start=time.perf_counter();s=state();sensor_done=time.perf_counter()
        if a.feedback_prediction_ms:
            from hardware_condition_profile import predict_state
            s=predict_state(s,a.feedback_prediction_ms*.001)
        ctl.clock[0]=clock+.6
        est=ctl.set_state(s,leg_fk=observer.last_fk if observer is not None and not a.feedback_prediction_ms else None)
        observed_rows.append(np.r_[s['dof_pos'][6:16],s['dof_vel'][6:16],s['base_quat'],s['base_ang'],s['base_vel'],s['contact']])
        if getattr(a,'geometry_source','provided')=='depth' and perceived_map is None and clock>=1.8-1e-8:
            from depth_obstacle_map import from_depth
            if current_depth is None:raise ValueError('Depth geometry requires a depth camera')
            world_from_cv=np.linalg.inv(env.camera.extrinsics)
            perceived_map=from_depth(current_depth,env.camera.intrinsics,world_from_cv,seed=a.seed+771,
                depth_noise_std=a.depth_noise_std,self_masker=self_masker,
                observed_proprio=np.r_[observed_rows[-1],s['base_pos']])
            measured=perceived_map.envelope
            a.height=measured['height'];a.depth=measured['depth'];a.near=measured['near']
            a.obstacle_width=measured['width']
            a.obstacle_y_min=measured['y_min'];a.obstacle_y_max=measured['y_max']
            if shared_tasks is not None:
                for key in ('height','depth','near','obstacle_width','obstacle_y_min','obstacle_y_max'):setattr(shared_tasks.config,key,getattr(a,key))
            perception_record=dict(clock_s=clock,envelope=measured,diagnostics=perceived_map.diagnostics)
            (a.out/'perception.json').write_text(json.dumps(perception_record,indent=2)+'\n')
            np.savez_compressed(a.out/'depth_observation.npz',depth=current_depth,
                intrinsics=env.camera.intrinsics,world_from_cv=world_from_cv,
                height_map=perceived_map.height,observed=perceived_map.observed,
                origin=perceived_map.origin,resolution=perceived_map.resolution)
            if hjepa_supervisor is not None:
                hjepa_supervisor.obstacle=dict(height=a.height,depth=a.depth,near=a.near)
                hjepa_supervisor.geometry_map=perceived_map
            print('DEPTH_OBSTACLE',json.dumps(perception_record),flush=True)
        if shared_tasks is not None:
            launch_time=a.launch_after_s if a.measured_support_launch else 2.
            if a.mode!='stand' and clock>=launch_time and shared_tasks.plan is None:
                shared_tasks.prepare(est)
            if hjepa_supervisor is not None and len(rows)%10==0:
                previous=None
                if len(rows)>=10:
                    previous=np.c_[np.asarray(rows[-10:])[:,1],np.asarray(tasks[-10:])[:,:12]].reshape(130)
                observed=np.r_[observed_rows[-1],s['base_pos']]
                hjepa_supervisor.observe(current_rgb,observed,previous,clock)
                hjepa_supervisor.choose(shared_tasks,est,s,clock)
            command=shared_tasks.update(est,s,clock,active=shared_tasks.plan is not None)
            if hjepa_supervisor is not None and hasattr(hjepa_supervisor,'adjust'):
                command=hjepa_supervisor.adjust(command,shared_tasks)
            elif clock>=2.9 and (getattr(a,'constant_task_bias_x',0.) or getattr(a,'constant_task_bias_y',0.)):
                from hjepa_predictive_feedback import bias_command
                command=bias_command(command,shared_tasks,[a.constant_task_bias_x,a.constant_task_bias_y])
            plan=shared_tasks.plan;landing=shared_tasks.landing;terminal=shared_tasks.terminal
            reference_origin=shared_tasks.reference_origin;plan_clock=shared_tasks.plan_clock
            gates=shared_tasks.gates;gate_fault=shared_tasks.gate_fault
            correction=shared_tasks.last_correction;phase=int(command['phase'][0])
        else:
            if warm:
                baseplan['com_position']=est['com_position'].copy();baseplan['com_velocity']=np.zeros(3)
                warm=False
            if a.mode!='stand' and clock>=2. and plan is None:
                anchors=np.array([est[k+'_ankle_position'] for k in ('right','left')])
                origin=np.array([0.,0.,np.mean([est[k+'_foot_position'][2] for k in ('right','left')])])
                local_feet=anchors-origin;local_com=baseplan['com_position']-origin
                planner=CrossingPlan if a.planner=='preview' else QuasistaticCrossingPlan
                plan=planner(local_com,local_feet,far=a.near+a.depth,height=a.height,clearance=a.clearance,landing_margin=a.margin,
                    transfer=a.transfer,swing=a.swing,middle=a.middle,second_swing=a.swing,swing_profile=a.profile,
                    x_delay=a.x_delay,
                    landing_targets=local_feet if a.mode=='probe' else None,
                    **(dict(crouch=a.crouch) if a.planner=='quasistatic' else dict(cop_outward_bias=a.cop_bias)))
                reference_origin=origin
                if a.dcm_landing:
                    landing=DCMLanding(plan,width=a.final_width,tracking_gain=a.foot_tracking,adaptive_x=a.adaptive_x,filter_tau=a.dcm_filter_tau)
                elif a.capture:
                    landing=CaptureLanding(plan,gain=a.capture,second_gain=a.capture,adapt_start=.15)
                    landing.max_correction=a.capture_limit
                    landing.adaptive_foot_width=True
            command={k:v.copy() for k,v in baseplan.items()}
            phase=0
            correction=np.zeros(3)
            if plan is not None:
                t=plan_clock if a.support_gate else max(0,clock-2.)
                if a.support_gate:
                    for boundary in (0,1,2,3):
                        end=plan.ends[boundary]
                        if boundary in gate_passed or not t<=end<=t+.00201:continue
                        check=continuous_sample(plan,end-1e-8)
                        support=0 if boundary==0 else 1 if boundary==2 else 1 if boundary==1 else 0
                        expected=check[1][:2]+check[2][:2]/plan.omega
                        actual=est['com_position'][:2]-reference_origin[:2]+est['com_velocity'][:2]/plan.omega
                        error=actual-expected
                        coincident=(boundary==2 and abs(plan.ends[2]-plan.ends[1])<1e-10)
                        if a.gate_source=='observable':
                            from native_sensor_estimator import support_ready
                            ready,error=support_ready(est,expected+reference_origin[:2],plan.omega,support,
                                boundary in (0,2) and not coincident,check[4][support,2]+reference_origin[2])
                        elif boundary in (0,2):
                            forces=env.robot.get_links_net_contact_force()[0,env.foot_ids,2].cpu().numpy().clip(0)
                            ready=bool(forces[support]>.55*max(forces.sum(),1.) and abs(error[1])<.004 and abs(error[0])<.025)
                        else:
                            ready=bool(s['contact'][support] and abs(est[('right','left')[support]+'_ankle_position'][2]-
                                (check[4][support,2]+reference_origin[2]))<.015)
                        gates.append([clock,boundary,float(ready),*error,gate_wait])
                        if ready:
                            gate_passed.add(boundary);gate_wait=0.;t=end+1e-8
                            # With zero middle double-support duration, landing
                            # and the next lift share one boundary. Landing contact
                            # qualifies both transitions. Do not silently omit the
                            # second transition from the audit.
                            if boundary==1 and abs(plan.ends[2]-end)<1e-10:
                                gate_passed.add(2)
                                gates.append([clock,2,1.,*error,0.])
                        else:
                            gate_wait+=.002;t=end-1e-8
                            if gate_wait>.35:gate_fault=True
                        break
                sample_time=t+a.feedback_prediction_ms*.001
                ref=continuous_sample(plan,sample_time);phase=1 if ref[0]==1 else 2 if ref[0]==3 else 0
                if landing is not None:
                    ref=landing.sample(sample_time,ref,dict(com=est['com_position']-reference_origin,
                        velocity=est['com_velocity'],time=clock,
                        acceleration=s.get('base_acc') if a.dcm_imu_acceleration else None,
                        feet=anchors_from_est(est)-reference_origin,
                        support_feet=np.array([est[k+'_foot_position'] for k in ('right','left')])-reference_origin))
                if ref[0]==4 and a.terminal_balance:
                    if terminal is None:terminal=TerminalBalanceReference(plan.omega,duration=a.balance_duration,forward_bias=a.stand_forward)
                    ref=list(ref)
                    ref[1],ref[2],ref[3]=terminal.sample(clock,est['com_position']-reference_origin,
                        est['com_velocity'],np.array([est[k+'_ankle_position'] for k in ('right','left')])-reference_origin)
                command.update(phase=np.array([phase]),mode=np.ones(1),
                    com_position=ref[1]+reference_origin,com_velocity=ref[2])
                if a.feedback:
                    corrected,correction=corrected_com_velocity(ref,est['com_position']-reference_origin,
                        phase,command['body_rot_matrix'],gain=a.feedback)
                    command['com_velocity']=corrected
                if phase and a.single_support=='support':
                    from native_support_dynamics import support_velocity_task
                    support=0 if phase==1 else 1
                    point=s.get('support_points',np.full((2,3),np.nan))[support]
                    if not np.isfinite(point).all():point=est[('right','left')[support]+'_foot_position']
                    velocity,acceleration=support_velocity_task(est['com_position'],est['com_velocity'],point,
                        plan.omega,ref[3],command['body_rot_matrix'])
                    command['com_position'][:2]=est['com_position'][:2]
                    velocity[2]=ref[2][2]
                    command['com_velocity']=velocity
                for k,side in enumerate(('right','left')):
                    command[side+'_foot_position']=ref[4][k]+reference_origin
                    command[side+'_foot_velocity']=ref[5][k]
                    command[side+'_foot_rot_matrix']=np.eye(3);command[side+'_foot_ang_rate']=np.zeros(3)
                plan_clock=t+.002 if gate_wait==0 else t
        drive,est,result=ctl.command(s,command,estimated=est);last_est=est
        contact_force_diagnostics.append(np.r_[clock,phase,est['foot_contacts'],result['contact_forces']])
        tasks.append(np.r_[command['com_position'],command['com_velocity'],
            command['right_foot_position'],command['left_foot_position'],
            est['right_ankle_position'],est['left_ankle_position'],est['com_velocity']])
        qp_status.append(result['qp_status'])
        feedback.append(correction)
        pending_commands.append((clock+a.command_delay_ms*.001,drive.copy()))
        available=[entry for entry in pending_commands if entry[0]<=clock+1e-9]
        if available:env.force_command=torch.tensor(available[-1][1],device=env.device,dtype=torch.float32)[None]
        pending_commands[:]=[entry for entry in pending_commands if entry[0]>clock+1e-9]
        tilt=float(np.degrees(np.arccos(np.clip(1-2*np.square(s['base_quat'][1:3]).sum(),-1,1))))
        rows.append([clock,phase,tilt,*s['base_pos'],*est['com_position'],*s['contact']])
        drives.append(drive);clock+=.002
        work_times.append([1000*(sensor_done-work_start),1000*(time.perf_counter()-work_start)])
        return torch.zeros((1,10),device=env.device)
    env.external_torque_controller=callback
    if a.video:env.camera.start_recording(save_to_filename=str(a.out/'execution.mp4'),fps=50)
    outcome='time_limit';maximum_tilt=0.;success=False;trial_complete=False
    try:
        for i in range(round(a.duration/.02) if a.mode!='stand' else 250):
            if a.video:
                render=env.camera.render(force_render=True,depth=getattr(a,'geometry_source','provided')=='depth')
                current_rgb=np.asarray(render[0]).copy()
                if render[1] is not None:current_depth=np.asarray(render[1]).copy()
            _,_,done,info=env.step(torch.zeros_like(env.action))
            maximum_tilt=max(maximum_tilt,max(r[2] for r in rows[-10:]))
            lo,hi,_=env.geometry()
            actual_torques.append(env.last['motor_torque_substeps'][0].cpu().numpy().copy())
            torque_envelopes.append(env.last['motor_envelope_substeps'][0].cpu().numpy().copy())
            foot_bounds.append(np.stack([lo[0].cpu().numpy(),hi[0].cpu().numpy()],axis=1))
            next_qpos.append(env.robot.get_qpos()[0].cpu().numpy().copy())
            physics.append(list(map(float,[clock,float(env.last['motor_velocity_substeps'].abs().max()),
                float(env.last['motor_current_peak'].max()),float(env.last['root_control_force'].abs().max()),
                float(env.last['actuator_operating_guard_fault'][0]),float(env.hit[0]),
                float(env.last['hold'][0]),*lo[0,:,0].cpu().numpy(),*lo[0,:,2].cpu().numpy()])))
            collision_links.update(env.robot.links[j].name for j in np.flatnonzero(
                env.last['obstacle_contact_links'][0].cpu().numpy()))
            if i%50==0:
                print(json.dumps(dict(sim_s=clock,tilt_deg=maximum_tilt,
                    foot_rear_x=physics[-1][7:9],obstacle_contact=bool(env.hit[0]))),flush=True)
            if maximum_tilt>15:outcome='tilt_over15';break
            if gate_fault:outcome='support_gate_timeout';break
            if done.any():
                success=bool(env.last['success'][0])
                outcome='crossing_success' if success else ('actuator_guard' if physics[-1][4] else 'physical_termination');break
            if a.mode=='probe' and clock>=10.-1e-6:outcome='probe_complete';trial_complete=True;break
            if a.mode=='stand' and clock>=5.-1e-6:outcome='stand_complete';trial_complete=True;break
    except BaseException as error:
        outcome='interrupted' if isinstance(error,KeyboardInterrupt) else 'software_error'
        raise
    finally:
        if a.video:env.camera.stop_recording()
        np.savez_compressed(a.out/'trace.npz',state=np.asarray(rows),motor_request=np.asarray(drives),
            tasks=np.asarray(tasks),qp_status=np.asarray(qp_status),physics=np.asarray(physics),
            com_velocity_correction=np.asarray(feedback),support_gates=np.asarray(gates),truth_robot_state=np.asarray(truth_rows),
            controller_proprio=np.asarray(observed_rows),applied_motor_torque=np.asarray(actual_torques),
            motor_envelope=np.asarray(torque_envelopes),foot_bounds=np.asarray(foot_bounds),next_qpos=np.asarray(next_qpos),
            sensor_packets=np.asarray(sensor_packets),estimation_error=np.asarray(estimation_errors),work_ms=np.asarray(work_times),
            dcm_landing_diagnostics=np.asarray(landing.diagnostics if isinstance(landing,DCMLanding) else []),
            contact_force_diagnostics=np.asarray(contact_force_diagnostics))
        result=dict(mode=a.mode,outcome=outcome,success=success,time_s=clock,max_tilt_deg=maximum_tilt,
            trial_complete=trial_complete or success,
            obstacle=dict(width_y_m=.50,depth_x_m=true_geometry['depth'],height_z_m=true_geometry['height'],near_face_x_m=true_geometry['near']+true_geometry['offset'],
                planned_near_face_x_m=a.near,placement_error_m=true_geometry['offset']),
            planner=dict(kind=a.planner,crouch_m=a.crouch,clearance_m=a.clearance,landing_margin_m=a.margin,transfer_s=a.transfer,
                swing_s=a.swing,middle_s=a.middle,profile=a.profile,x_delay=a.x_delay,cop_outward_bias_m=a.cop_bias),
            preview_feedback_gain=a.feedback,capture_gain=a.capture,capture_limit_m=a.capture_limit,
            terminal_balance=a.terminal_balance,balance_duration_s=a.balance_duration,support_gate=a.support_gate,backend=a.backend,
            dcm_landing=a.dcm_landing,final_width_m=a.final_width,foot_tracking_gain=a.foot_tracking,
            standing_com_forward_bias_m=a.stand_forward,
            adaptive_fore_aft_landing=a.adaptive_x,
            feedback=dict(state_source=a.state_source,gate_source=a.gate_source,
                receives_base_truth=observer is None,receives_contact_force=a.gate_source=='force',
                translation_estimator='rolling_sole_contact_inertial' if a.state_source in ('native-contact','native-rolling') else a.state_source,
                contact_switches='synthetic independent native-forward toe/heel, 1.5mm geometric threshold, two-sample debounce' if observer else 'per-foot force threshold',
                imu_replay=str(a.imu_replay) if a.imu_replay else None,
                velocity_filter=observer is not None and not a.no_velocity_filter,
                kf_contact_point=a.kf_contact_point,moving_orientation_gain=a.moving_orientation_gain,
                velocity_lead=a.velocity_lead,
                velocity_smoothing_tau_s=a.velocity_smoothing_tau,
                imu_stationary_calibration=observer.calibration.diagnostics() if observer is not None and observer.calibration is not None else None,
                contact_velocity_tau_s=a.contact_velocity_tau,
                prediction_ms=a.feedback_prediction_ms,dcm_filter_tau_s=a.dcm_filter_tau,
                dcm_imu_acceleration=a.dcm_imu_acceleration,
                single_support_task=a.single_support,
                motor_response_ms=a.motor_response_ms,command_delay_ms=a.command_delay_ms),
            plant=dict(nominal_urdf_mass_kg=nominal_mass,mass_scale=a.mass_scale,friction=a.friction,battery_voltage_V=a.battery_voltage),
            perturbations=dict(motor=perturbations,sensor_noise_level=a.sensor_noise,
                encoder_white_std_rad=.0005*a.sensor_noise,
                encoder_noise_coordinate='native DH' if observer else 'URDF',
                gyro_white_std_rad_s=0. if a.imu_replay else .01*a.sensor_noise,
                orientation_white_std_rad=0. if observer else .001*a.sensor_noise,calibrated=False),
            metrics=dict(max_motor_speed_rad_s=max((r[1] for r in physics),default=0),
                max_motor_current_A=max((r[2] for r in physics),default=0),
                max_root_control_force=max((r[3] for r in physics),default=0),
                obstacle_contact=any(r[5] for r in physics),
                obstacle_collision_links=sorted(collision_links),
                final_foot_rear_x_m=physics[-1][7:9] if physics else [],
                required_foot_rear_x_m=true_geometry['near']+true_geometry['offset']+true_geometry['depth']+.005),
            qp_status_counts={str(k):int(v) for k,v in zip(*np.unique(qp_status,return_counts=True))},
            hardware_actuated=False,no_base_support=True,controller='Saved native WBC math in private arrays; '+a.state_source,
            limitation='Offline physics; IMU mounting, switch geometry, actuation delay and model parameters remain uncalibrated; no Khadas timing qualification',wall_s=time.monotonic()-started,
            native_source=str(a.repo.resolve()))
        result['arguments']={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
        result['obstacle']['family']='box' if obstacle_spec is None else obstacle_spec['family']
        result['obstacle']['width_y_m']=.5 if obstacle_spec is None else obstacle_spec['envelope']['width']
        result['obstacle']['parts']=1 if obstacle_spec is None else len(obstacle_spec['parts'])
        result['geometry_input']=dict(source=getattr(a,'geometry_source','provided'),perception=perception_record,
            actual_geometry_used_for_success_only=true_geometry)
        result['physics_engine']=getattr(a,'physics_engine','genesis')
        result['contact_recovery']=dict(enabled=getattr(a,'restore_unloaded_foot',False),
            unloaded_foot_commands=getattr(ctl,'unloaded_recovery_commands',0),
            physical_contact_forces_never_fabricated=True)
        if getattr(env,'detour_route_audit',None) is not None:
            result['detour_route_audit']=env.detour_route_audit.report()
        result['workspace']=dict(lateral_half_width_m=getattr(a,'lateral_workspace',.24),
            definition='Declared task workspace; motor, collision and attitude guards remain independent')
        result['strategy']=dict(type=getattr(a,'strategy','cross'),events=getattr(shared_tasks,'strategy_events',[]))
        if work_times:
            result['host_compute_ms']=dict(zip(('median','p95','p99','max'),np.percentile(np.asarray(work_times)[50:,1] if len(work_times)>50 else np.asarray(work_times)[:,1],[50,95,99,100]).tolist()))
        if estimation_errors:
            errors=np.asarray(estimation_errors)
            moving=errors[errors[:,0]>=2.]
            if not len(moving):moving=errors
            result['estimation_metrics']=dict(max_velocity_error_m_s=float(np.linalg.norm(errors[:,4:7],axis=1).max()),
                max_orientation_error_deg=float(np.degrees(np.linalg.norm(errors[:,7:10],axis=1).max())),
                max_translation_drift_m=float(np.linalg.norm(errors[:,1:4]-errors[0,1:4],axis=1).max()),
                moving_velocity_error_p95_m_s=float(np.percentile(np.linalg.norm(moving[:,4:7],axis=1),95)))
        result['source_sha256']=source_hashes
        if contact_force_diagnostics:
            diagnostic=np.asarray(contact_force_diagnostics);normal=diagnostic[:,6:].reshape(-1,4,3)[:,:,2]
            absent=diagnostic[:,2:6]<.5
            result['contact_force_audit']=dict(contact_aware_wbc=a.contact_aware_wbc,
                max_requested_normal_force_at_absent_contact_N=float(np.max(np.where(absent,normal,0.))),
                absent_contact_points_with_over_1N_requested=int(np.sum(absent&(normal>1.))))
        if plan is not None:
            result['effective_preview']=dict(initial_com=plan.com0.tolist(),initial_velocity=getattr(plan,'velocity0',np.zeros(3)).tolist(),
                phase_ends_s=plan.ends.tolist(),cop_outward_bias_m=plan.cop_outward_bias,
                measured_support_launch=a.measured_support_launch)
        (a.out/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,required=True);p.add_argument('--fixture',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--mode',choices=('stand','probe','cross'),default='stand')
    p.add_argument('--height',type=float,default=.04);p.add_argument('--depth',type=float,default=.05)
    p.add_argument('--near',type=float,default=.08);p.add_argument('--clearance',type=float,default=.03)
    p.add_argument('--margin',type=float,default=.065);p.add_argument('--friction',type=float,default=.8)
    p.add_argument('--transfer',type=float,default=1.);p.add_argument('--swing',type=float,default=.6)
    p.add_argument('--middle',type=float,default=.2);p.add_argument('--duration',type=float,default=14.)
    p.add_argument('--second-swing',type=float,default=None)
    p.add_argument('--seed',type=int,default=9101);p.add_argument('--profile',choices=('cycloid','plateau'),default='plateau')
    p.add_argument('--backend',choices=('cpu','gpu'),default='gpu')
    p.add_argument('--physics-engine',choices=('genesis','mujoco'),default='genesis')
    p.add_argument('--feedback',type=float,default=0.,help='Bounded preview acceleration/position feedback gain, offline candidate')
    p.add_argument('--capture',type=float,default=0.,help='Measured DCM landing correction gain')
    p.add_argument('--x-delay',type=float,default=.15,help='Delay horizontal swing so toes rise before entering the bar')
    p.add_argument('--support-gate',action='store_true',help='Wait for measured DCM and contact readiness before lifting or changing support')
    p.add_argument('--planner',choices=('preview','quasistatic'),default='preview')
    p.add_argument('--crouch',type=float,default=.025)
    p.add_argument('--cop-bias',type=float,default=0.)
    p.add_argument('--capture-limit',type=float,default=.10)
    p.add_argument('--terminal-balance',action='store_true')
    p.add_argument('--balance-duration',type=float,default=.6)
    p.add_argument('--dcm-landing',action='store_true')
    p.add_argument('--final-width',type=float,default=.13)
    p.add_argument('--foot-tracking',type=float,default=0.)
    p.add_argument('--stand-forward',type=float,default=0.)
    p.add_argument('--mass-scale',type=float,default=1.)
    p.add_argument('--sensor-noise',type=float,default=0.)
    p.add_argument('--motor-noise',type=float,default=0.)
    p.add_argument('--adaptive-x',action='store_true')
    p.add_argument('--state-source',choices=('truth','native-kf','native-contact','native-rolling'),default='truth')
    p.add_argument('--sole-geometry',type=Path)
    p.add_argument('--gate-source',choices=('force','observable'),default='force')
    p.add_argument('--imu-replay',type=Path)
    p.add_argument('--no-velocity-filter',action='store_true')
    p.add_argument('--motor-response-ms',type=float,default=10.)
    p.add_argument('--command-delay-ms',type=float,default=0.)
    p.add_argument('--kf-contact-point',choices=('ankle','switch'),default='ankle')
    p.add_argument('--moving-orientation-gain',type=float,default=.001)
    p.add_argument('--velocity-lead',type=float,default=0.)
    p.add_argument('--contact-velocity-tau',type=float,default=.02)
    p.add_argument('--velocity-smoothing-tau',type=float,default=0.)
    p.add_argument('--imu-calibrate',action='store_true')
    p.add_argument('--feedback-prediction-ms',type=float,default=0.)
    p.add_argument('--dcm-filter-tau',type=float,default=0.)
    p.add_argument('--dcm-imu-acceleration',action='store_true')
    p.add_argument('--obstacle-offset',type=float,default=0.)
    p.add_argument('--single-support',choices=('preview','support'),default='preview')
    p.add_argument('--task-controller',choices=('legacy','shared'),default='legacy')
    p.add_argument('--allow-prediction-contact-bypass',action='store_true',help='Diagnostic reproduction of old predictive phase bypass')
    p.add_argument('--terminal-controller',choices=('polynomial','dcm'),default='polynomial')
    p.add_argument('--initial-native-angles',type=Path)
    p.add_argument('--pre-balance-forward-shift-m',type=float,default=0.)
    p.add_argument('--pre-balance-height-change-m',type=float,default=0.)
    p.add_argument('--final-capture-forward-bias',type=float,default=0.)
    p.add_argument('--measured-plan-start',action='store_true')
    p.add_argument('--tracking-law',choices=('legacy','acceleration'),default='legacy')
    p.add_argument('--lift-wait-controller',choices=('legacy','dcm'),default='legacy')
    p.add_argument('--early-second-capture',action='store_true')
    p.add_argument('--stance-yaw-constraint',action='store_true')
    p.add_argument('--stance-yaw-zero-ff',action='store_true')
    p.add_argument('--stance-yaw-preparation-only',action='store_true')
    p.add_argument('--measured-support-launch',action='store_true')
    p.add_argument('--launch-support-fraction',type=float,default=.8)
    p.add_argument('--launch-after-s',type=float,default=1.)
    p.add_argument('--launch-capture-footprints',action='store_true')
    p.add_argument('--launch-crouch-m',type=float,default=.025)
    p.add_argument('--consistent-swing-velocity',action='store_true')
    p.add_argument('--contact-aware-wbc',action='store_true')
    p.add_argument('--stance-pitch-weight',type=float,default=0.)
    p.add_argument('--battery-voltage',type=float,default=14.8)
    p.add_argument('--obstacle-spec',type=Path,help='Fixed obstacle shape JSON; simulator setup only')
    p.add_argument('--geometry-source',choices=('provided','depth'),default='provided')
    p.add_argument('--depth-noise-std',type=float,default=.0005)
    p.add_argument('--depth-self-mask',action='store_true',help='Exclude estimated URDF body from depth cloud')
    p.add_argument('--motion-aware-imu',action='store_true',help='Use measured motion to gate gravity correction during settling')
    p.add_argument('--constant-task-bias-x',type=float,default=0.,help='Offline counterfactual data collection only')
    p.add_argument('--constant-task-bias-y',type=float,default=0.,help='Offline counterfactual data collection only')
    p.add_argument('--strategy',choices=('cross','bypass'),default='cross')
    p.add_argument('--obstacle-width',type=float,default=.5,help='Provided-geometry baseline only; depth mode overwrites this')
    p.add_argument('--bypass-lateral-m',type=float,default=.14)
    p.add_argument('--lateral-workspace',type=float,default=.24,help='Declared half-width of the physical task floor region')
    p.add_argument('--hjepa-checkpoint',type=Path,help='Offline physics only: online H-JEPA clearance selection')
    p.add_argument('--hjepa-experiment',type=Path,help='Frozen H-JEPA train-data normalization/support source')
    p.add_argument('--hjepa-controller',choices=('clearance','predictive'),default='clearance')
    p.add_argument('--hjepa-no-hierarchy',action='store_true')
    p.add_argument('--hjepa-subgoal-alignment',choices=('legacy80ms','trained_overlap'),default='legacy80ms')
    p.add_argument('--hjepa-no-risk',action='store_true')
    p.add_argument('--hjepa-dynamics-screen',action='store_true',help='Analytic contact/torque feasibility of top neural candidates')
    p.add_argument('--hjepa-replanning-interval',type=float,default=.08)
    p.add_argument('--hjepa-proposal',type=Path,help='Optional train-trajectory-only teacher-distilled candidate ranker')
    p.add_argument('--hjepa-candidate-mode',choices=('full','proposal','adaptive'),default='full')
    p.add_argument('--hjepa-coarse-horizon',type=float,choices=(.24,.96),default=.24)
    p.add_argument('--hjepa-execution-mode',choices=('continuous','option'),default='continuous')
    p.add_argument('--hjepa-outcome-probe',type=Path,help='Optional train-only supervised readout of imagined option completion')
    p.add_argument('--video',action='store_true');main(p.parse_args())
