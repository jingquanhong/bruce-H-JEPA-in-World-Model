#!/usr/bin/env python3
"""Execute one planned crossing through actual Genesis physics, without PPO."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import time

import numpy as np
import torch
from PIL import Image

from crossing_verified_env import VerifiedCrossingEnv
from model_based_crossing import WalkingWBC, CrossingPlan, CaptureLanding
from train_crossing_verified import TraceWriter, write_json


def main(a,reuse_env=None):
    finite_bounds=dict(motor_response_ms=(.5,50.),local_motor_damping=(0.,.2),
        command_predict_ms=(0.,20.),torque_lead_ms=(0.,20.),native_velocity_lead=(0.,1.2),
        stand_prepare_seconds=(0.,8.),stand_recenter_seconds=(0.,2.),
        inertial_velocity_tau=(.005,1.),accel_bias_std=(0.,1.),plant_mass_scale=(.75,1.30),com_integral_gain=(0.,3.),
        ik_kp=(0.,80.),ik_kd=(0.,4.),swing_forward_fraction=(0.,1.))
    for name,(low,high) in finite_bounds.items():
        value=getattr(a,name)
        if not np.isfinite(value) or not low<=value<=high:raise ValueError(f'{name} outside [{low}, {high}]')
    if a.inertial_estimator and not a.contact_estimator:raise ValueError('Inertial mode requires contact estimator')
    if a.native_orientation and (not a.contact_estimator or not a.hardware_profile):
        raise ValueError('Native IMU orientation requires contact estimation and a hardware IMU profile')
    if a.firmware_force and not a.hardware_profile:raise ValueError('Native force mode requires hardware coordinate mapping')
    if a.whole_body_ik and not a.firmware_force:raise ValueError('Whole-body IK requires native force mode')
    if a.adaptive_static_load and not a.controller_rpc:raise ValueError('Adaptive load law requires portable computation core')
    if a.controller_rpc and not a.firmware_force:raise ValueError('CPU RPC requires native force actuation in the simulated plant')
    if a.hold_seconds<1 or a.noise_level<0 or (a.motor_noise_level is not None and a.motor_noise_level<0) or a.feedback_delay_steps<0:
        raise ValueError('Require at least 1s settling, nonnegative perturbations and delay')
    if a.com_damping_scale<=0 or a.lqr_effort<=0 or a.lqr_gain_scale<0:
        raise ValueError('Damping/effort must be positive and LQR scale nonnegative')
    if (a.tracking_lqr or a.tracking_local_encoder) and not a.tracking_reference:
        raise ValueError('Experimental tracking requires a verified physical reference')
    if a.tracking_local_encoder and (a.tracking_lqr or a.tracking_com_kp or a.tracking_com_kd):
        raise ValueError('Local encoder and host translational feedback require further time-alignment validation')
    torch.set_num_threads(1)
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    lock=(out.parent/'.single_gpu_training.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cfg={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
    cfg.update(controller='LIP_preview_point_contact_WBC',learning=False,
               actuation='joint_torque',action_semantics='4 consecutive 5ms requested joint torque vectors',
               hardware_qualified=False,initialization_only_pose_writes=True)
    if a.firmware_force:
        cfg.update(actuation='native_BEAR_direct_force',action_semantics='4 consecutive host commands: motor feedforward Nm, raw motor position rad, motor velocity rad/s (30 each)',
            local_servo_model_Hz=1000,force_P_measured=10.,force_D_measured=1.,force_gain_output_unit_assumption='Iq amperes',exact_firmware_model=False)
    write_json(out/'config.json',cfg)
    write_json(out/'process.json',dict(pid=os.getpid(),started_unix=time.time()))
    source=out/'source';source.mkdir();hashes={}
    for name in ('model_based_crossing.py','run_model_crossing.py','crossing_verified_env.py',
                 'rl_crossing_noarm_env.py','koala_actuator.py','bruce_expert.py','qualification.py',
                 'bear_force_reference.py','static_load_estimator.py','crossing_core_rpc_client.py','crossing_core_rpc_server.py','five_cm_crossing_core.py','crossing_ik_impedance.py','crossing_split_transfer.py','crossing_standing_preparation.py','measured_crossing_plan.py','native_imu_orientation.py','reusable_wbc_qp.py',
                 'crossing_anchored_estimator.py','crossing_inertial_estimator.py','crossing_accelerometer.py','bruce_hardware_frames.py','hardware_condition_profile.py','crossing_robustness.py','crossing_contact_estimator.py','trajectory_crossing_controller.py','crossing_lqr.py'):
        p=Path(__file__).with_name(name);shutil.copy2(p,source/name);hashes[name]=hashlib.sha256(p.read_bytes()).hexdigest()
    write_json(out/'source_manifest.json',hashes)
    initial_native_pose=getattr(a,'initial_native_pose',None)
    signature=(a.height,a.center,a.thickness,a.body_height,a.friction,bool(a.video or a.live),
               str(initial_native_pose),a.firmware_force)
    maximum_steps=max(400,int(np.ceil((a.stand_prepare_seconds+a.transfer+a.swing+a.middle+
        (a.swing if a.second_swing is None else a.second_swing)+1.6+a.hold_seconds+3.)/.02)))
    if a.measured_transfer:maximum_steps=max(maximum_steps,1200)
    if a.standing_only:maximum_steps=max(maximum_steps,int(np.ceil(a.standing_test_seconds/.02))+1)
    if reuse_env is None:
        env=VerifiedCrossingEnv(n_envs=1,height=a.height,center=a.center,thickness=a.thickness,
            body_height=a.body_height,friction=a.friction,seed=a.seed,max_steps=maximum_steps,
            randomize=a.randomize,motor_realism=True,camera=a.video or a.live,
            render_env_idx=0 if a.video or a.live else None,firmware_force=a.firmware_force)
        env.crossing_signature=signature
    else:
        env=reuse_env
        if env.crossing_signature!=signature:raise ValueError('Scene settings changed; create a new environment')
        torch.manual_seed(a.seed);np.random.seed(a.seed)
        env.randomize=a.randomize
        env.scene.reset()  # Clear contact-solver warm starts and prior control state.
        env.reset(torch.arange(1,device=env.device));env.observe()
    global LAST_ENV
    LAST_ENV=env
    if not hasattr(env,'unperturbed_total_mass'):
        env.unperturbed_total_mass=float(env.robot.get_mass().reshape(-1)[0])
    env.robot.set_mass(env.unperturbed_total_mass*a.plant_mass_scale)
    write_json(out/'plant_mass.json',dict(nominal_URDF_mass_kg=env.unperturbed_total_mass,
        plant_mass_kg=env.unperturbed_total_mass*a.plant_mass_scale,
        controller_mass_scale=a.controller_mass_scale,
        controller_mass_not_adapted_to_plant=True,
        assumption='Separate fixed controller assumption and uniform plant mass/inertia scaling; actual robot weight not measured'))
    if initial_native_pose is not None:
        # Calibrated joint coordinates come from the unchanged onboard IK or
        # a measured stationary pose. Only the initial world frame is aligned
        # here; no pose/velocity writes occur after physics starts.
        import pinocchio as pin
        import bruce_expert as bx
        from bruce_hardware_frames import native_to_urdf
        from crossing_contact_estimator import ContactEstimator
        pose=json.loads(initial_native_pose.read_text())
        calibrated=np.zeros(22)
        calibrated[6:16]=native_to_urdf(pose['native_DH_joint_position_rad'])
        if np.any(calibrated[6:16]<env.lower.cpu().numpy()) or np.any(calibrated[6:16]>env.upper.cpu().numpy()):
            raise ValueError('Calibrated native pose violates URDF joint limits')
        q0=bx.row_to_pin(calibrated);model=bx._PIN['model'];data=model.createData()
        pin.forwardKinematics(model,data,q0);pin.updateFramePlacements(model,data)
        soles=ContactEstimator(model,q0,bx.URDF)
        feet=[];bottom=[]
        for k,side in enumerate(('r','l')):
            placement=data.oMf[model.getFrameId('ankle_pitch_link_'+side)]
            feet.append(placement.translation.copy())
            bottom.append((soles.vertices[k]@placement.rotation.T+placement.translation)[:,2].min())
        feet=np.asarray(feet)
        calibrated[:3]=[-feet[:,0].mean(),-feet[:,1].mean(),-min(bottom)+.0005]
        env.row=calibrated
        env.nominal=torch.tensor(calibrated[6:16],device=env.device,dtype=torch.float32)
        env.initial=torch.tensor(np.r_[calibrated[:3],[1.,0,0,0],calibrated[6:16]],device=env.device,dtype=torch.float32)
        env.reset(torch.arange(1,device=env.device),first=True);env.observe()
        shutil.copy2(initial_native_pose,out/'initial_native_pose.json')
        write_json(out/'initial_pose_alignment.json',dict(row=calibrated.tolist(),
            source=str(initial_native_pose),kind='native joint pose + sole-to-floor world alignment',
            live_state_pose_writes=False))
    if getattr(a,'no_obstacle',False):
        env.box.set_pos(np.array([5.,0.,a.height/2]))
        write_json(out/'empty_floor_trial.json',dict(obstacle_removed_before_motion=True,virtual_crossing_geometry_retained=True))
    env.required_hold_steps=int(round(a.hold_seconds/.02))
    env.max_steps=maximum_steps
    env.actuators.local_damping=a.local_motor_damping
    env.actuators.noise_rng=torch.Generator(device=env.device).manual_seed(a.seed+20000)
    env.actuators.response_time_s=a.motor_response_ms*.001;env.actuators.torque_gain=1.
    env.actuators.torque_noise_std=0.;env.actuators.torque_bias=0.
    noise=None;motor_level=a.noise_level if a.motor_noise_level is None else a.motor_noise_level
    if a.noise_level or motor_level or a.feedback_delay_steps:
        from crossing_robustness import FeedbackNoise
        noise=FeedbackNoise(a.seed+10000,a.noise_level,a.feedback_delay_steps)
        motor_noise=env.actuators.configure_perturbations(a.seed+20000,motor_level) if motor_level else {'enabled':False}
        if motor_level:
            env.actuators.response_time_s*=a.motor_response_ms/10.
            motor_noise['response_time_range_s']=[v*a.motor_response_ms/10. for v in motor_noise['response_time_range_s']]
        write_json(out/'perturbations.json',dict(feedback=noise.config,motor=motor_noise,
                   hardware_calibrated=False,truth_used_only_for_evaluation=False,
                   limitation='Controller uses perturbed simulator fused-state outputs; real state estimator not yet qualified'))
    hardware=None
    env.actuators.native_frames=bool(a.hardware_profile)
    rotor_diagonal=None
    if a.hardware_profile:
        from hardware_condition_profile import HardwareConditions
        hardware=HardwareConditions(a.hardware_profile,a.seed)
        write_json(out/'hardware_conditions.json',hardware.config)
        env.actuators.voltage.fill_(hardware.config['battery_voltage_V'])
        _,vm,_=env.actuators.native_maps(env.state[4])
        rotor_diagonal=(.00182*vm[0].square().sum(0)).cpu().numpy()
        env.robot.set_dofs_armature(rotor_diagonal,dofs_idx_local=env.joint_ids)
    else:
        env.robot.set_dofs_armature((.00182*env.actuators.jb.square().sum(0)).cpu().numpy(),dofs_idx_local=env.joint_ids)
    row=env.row.copy();row[:3]=env.state[0][0].cpu().numpy()
    row[6:16]=env.state[4][0].cpu().numpy()
    ctl=WalkingWBC(row,attitude_scale=a.attitude_scale,com_weight=a.com_weight,
                   swing_weight=a.swing_weight,stance_weight=a.stance_weight,
                   contact_aware=a.contact_aware,stance_kp=a.stance_kp,hard_contact=a.hard_contact,
                   foot_attitude_weight=a.foot_attitude_weight,predictive_speed_limit=a.predictive_speed_limit,
                   landing_priority=a.landing_priority,hip_yaw_weight=a.hip_yaw_weight,
                   posture_weight=a.posture_weight,mesh_contacts=a.mesh_contacts,
                   stance_orientation_weight=a.stance_orientation_weight,com_damping_scale=a.com_damping_scale,
                   native_frames=bool(a.hardware_profile),controller_mass_scale=a.controller_mass_scale)
    ctl.rotor_diagonal=rotor_diagonal
    ctl.persistent_qp=a.persistent_qp
    ctl.com_integral_gain=a.com_integral_gain
    if a.vertical_com_integral:ctl.com_integral_axes=np.array([0.,0.,1.])
    if a.tracking_reference:
        from trajectory_crossing_controller import TrajectoryTracker
        reference_cfg=json.loads((a.tracking_reference/'config.json').read_text())
        for key in ('height','thickness','center','body_height'):
            if abs(getattr(a,key)-reference_cfg[key])>1e-9:raise ValueError('Tracking reference scene mismatch: '+key)
        if not json.loads((a.tracking_reference/'result.json').read_text())['strict_success']:
            raise ValueError('Tracking reference must be a verified complete crossing')
        if a.tracking_lqr:
            if not a.contact_estimator:raise ValueError('LQR requires proprioceptive translation estimation')
            from crossing_lqr import CrossingLQR
            ctl=CrossingLQR(ctl,a.tracking_reference,a.feedback_delay_steps if not a.predict_feedback else 0,a.lqr_effort,a.lqr_gain_scale)
        else:ctl=TrajectoryTracker(ctl,a.tracking_reference,a.tracking_kp,a.tracking_kd,a.imu_balance_kp,a.imu_balance_kd,
            delay_steps=a.feedback_delay_steps if not a.predict_feedback else 0,
            motor_pid=a.tracking_motor_pid,ki=a.tracking_ki,joint_scaling=a.tracking_joint_scaling,
            stiff_hips=a.tracking_stiff_hips,com_kp=a.tracking_com_kp,com_kd=a.tracking_com_kd,
            hip_multiplier=a.tracking_hip_multiplier,com_acc_limit=a.tracking_com_acc_limit,
            local_encoder=a.tracking_local_encoder)
        if (a.tracking_com_kp or a.tracking_com_kd) and not a.contact_estimator:
            raise ValueError('Tracking COM feedback requires proprioceptive contact estimator')
        cfg.update(controller='recorded_motor_PID_IMU' if a.tracking_motor_pid else 'recorded_joint_PD_IMU',
            live_base_translation_ground_truth_used_for_torque=False)
        if a.tracking_lqr:cfg['controller']='physical_trajectory_TVLQR_contact_estimator'
        if a.tracking_local_encoder:
            cfg.update(controller='physical_trajectory_local_motor_PID_delayed_IMU',
                local_servo_simulation_hz=200,local_servo_exact_firmware_model=False)
        write_json(out/'config.json',cfg)
    Plan=CrossingPlan
    if a.measured_transfer:
        from measured_crossing_plan import MeasuredCrossingPlan
        Plan=MeasuredCrossingPlan
    preparation=None
    motion_start=a.stand_prepare_seconds
    plan_com=ctl.com0.copy()
    if a.prepare_motion_stance:
        from crossing_standing_preparation import StandingPreparation
        preparation=StandingPreparation(ctl.com0,ctl.feet0,a.prepare_com_x,
            a.motion_com_height,a.stand_prepare_seconds,a.prepare_transition_seconds,position_tolerance=a.prepare_position_tolerance)
        plan_com=preparation.target.copy();motion_start=None
    plan=Plan(plan_com,ctl.feet0,far=a.center+a.thickness/2,height=a.height,
                      swing=a.swing,transfer=a.transfer,middle=a.middle,
                      landing_margin=a.landing_margin,clearance=a.clearance,
                      settle_forward_bias=a.settle_forward_bias,
                      swing_profile=a.swing_profile,x_delay=a.x_delay,
                      cop_outward_bias=a.cop_outward_bias,second_swing=a.second_swing,
                      **({'motion_height':a.motion_com_height,'support_tolerance':a.support_tolerance,
                          'support_velocity_limit':a.support_velocity_limit,
                          'follow_support':a.follow_support} if a.measured_transfer else {}))
    np.savez(out/'plan.npz',lip_state=plan.solution,feet0=plan.feet0,feet1=plan.feet1,
             feet2=plan.feet2,ends_s=plan.ends,com0=plan.com0,dt=plan.dt)
    write_json(out/'plan_validation.json',dict(solver_residual=plan.residual,duration_s=float(plan.ends[-1])))
    capture=CaptureLanding(plan,a.capture_gain,a.second_capture_gain,a.early_capture,
        a.first_capture_bias,a.capture_adapt_start,a.stand_recenter_seconds) if a.capture_gain or a.second_capture_gain or a.early_capture else None
    if a.measured_transfer:capture=None
    if capture is not None:
        capture.max_correction=a.capture_max_correction
        capture.minimum_first_y=a.capture_minimum_first_y
        capture.adaptive_foot_width=a.adaptive_foot_width
    split_transfer=None
    if a.split_forward_transfer:
        if a.measured_transfer:raise ValueError('Split transfer requires the dynamic lateral preview')
        from crossing_split_transfer import SplitForwardTransfer
        split_transfer=SplitForwardTransfer(plan,a.swing_forward_fraction)
    observer=None;accelerometer=None;imu_samples=[];orientation=None
    if a.contact_estimator:
        from crossing_contact_estimator import ContactEstimator
        from rl_crossing_noarm_env import NOARM_URDF
        if a.inertial_estimator:
            if hardware is None or hardware.gyro_replay is None:raise ValueError('Inertial estimator requires measured IMU replay profile')
            from crossing_inertial_estimator import InertialContactEstimator
            from crossing_accelerometer import IntervalAccelerometer
            accelerometer=IntervalAccelerometer(hardware.config['gyro_replay_file'],hardware.gyro_replay_phase,a.seed,a.accel_bias_std)
            observer=InertialContactEstimator(ctl.model,ctl.q0,NOARM_URDF,velocity_tau_s=a.inertial_velocity_tau)
            write_json(out/'accelerometer_model.json',accelerometer.config)
        else:
            observer=ContactEstimator(ctl.model,ctl.q0,NOARM_URDF)
        write_json(out/'state_estimator.json',dict(kind='anchored rolling contact + interval IMU horizontal velocity' if a.inertial_estimator else 'rolling contact kinematics + IMU fused attitude/rate',
            live_base_position_velocity_truth_used=False,initial_alignment='initial calibrated standing pose',
            raw_imu_integration_qualified=False,hardware_qualified=False,
            interval_imu_buffer_required_for_real_adapter=bool(a.inertial_estimator)))
    if a.native_orientation:
        from native_imu_orientation import NativeIMUOrientation
        from crossing_accelerometer import IntervalAccelerometer
        if hardware.gyro_replay is None:raise ValueError('Native IMU orientation requires measured passive IMU replay')
        if accelerometer is None:
            accelerometer=IntervalAccelerometer(hardware.config['gyro_replay_file'],hardware.gyro_replay_phase,a.seed,a.accel_bias_std)
        orientation=NativeIMUOrientation()
        write_json(out/'orientation_estimator.json',dict(kind='native v0.0.5 previous-gyro prediction and gravity correction',
            rate_Hz=500,initialization='level zero-heading calibration',live_rotation_truth_used=False,
            standing_gain=.002,moving_gain=.001,accelerometer=accelerometer.config,hardware_qualified=False))
    force_reference=None
    if a.firmware_force:
        from bear_force_reference import BearForceReference
        from bruce_hardware_frames import motor_state
        force_reference=BearForceReference(a.contact_landing_ik)
        if a.whole_body_ik:
            from crossing_ik_impedance import WholeBodyIKImpedance
            force_reference=WholeBodyIKImpedance(a.ik_kp,a.ik_kd)
        initial_motor=motor_state(row[6:16],np.zeros(10))[0]
        hardware.last=np.r_[np.zeros(10),initial_motor,np.zeros(10)]
    rpc=None;rpc_stderr=None
    if a.controller_rpc:
        from crossing_core_rpc_client import ControllerRPC
        rpc_stderr=(out/'controller_rpc.stderr.log').open('w')
        rpc_profile=dict(cfg,controller_rotor_diagonal=rotor_diagonal.tolist())
        rpc=ControllerRPC(json.loads(a.controller_rpc.read_text()),row,rpc_profile,rpc_stderr)
        write_json(out/'controller_rpc_metadata.json',rpc.metadata)
        cfg.update(controller_execution_host=rpc.metadata['hostname'],controller_rpc_motor_access=False,
            rpc_wall_latency_scope='Recorded separately; physics time does not advance while waiting. Local actuator latency uses the declared measured/assumed profile.')
        write_json(out/'config.json',cfg)
    previous_requested=None;torque_slope=np.zeros(10)
    clock=0.;callback_steps=0;controller_states=[];controller_diagnostics=[];sensor_proprio=[];observed_states=[];local_encoders=[]
    reference_samples=[];requested_torques=[];requested_drives=[]
    torque_sensor_samples=[];load_scale_samples=[];torque_sensor_rng=np.random.default_rng(a.seed+73500)
    def controller():
        nonlocal clock,callback_steps,previous_requested,torque_slope,motion_start
        qp=env.robot.get_qpos()[0].cpu().numpy()
        state=dict(base_pos=qp[:3],base_quat=qp[3:7],
            base_vel=env.robot.get_links_vel(links_idx_local=[0])[0,0].cpu().numpy(),
            base_ang=env.robot.get_links_ang(links_idx_local=[0])[0,0].cpu().numpy(),
            dof_pos=env.robot.get_dofs_position()[0].cpu().numpy(),
            dof_vel=env.robot.get_dofs_velocity()[0].cpu().numpy(),
            contact=(env.robot.get_links_net_contact_force()[0,env.foot_ids,2]>3).cpu().numpy())
        if a.adaptive_static_load:
            state['motor_torque_sensor_Nm']=env.actuators.actual_torque[0].cpu().numpy().copy()+torque_sensor_rng.normal(0,.02,10)
        truth=state
        if noise is not None:state=noise.apply(truth)
        if hardware is not None:state=hardware.observe(state,a.native_velocity_lead)
        if noise is not None and a.predict_feedback:state=noise.predict(state)
        if accelerometer is not None:
            state['imu_specific_force_body']=accelerometer.observe(truth)
            imu_samples.append(state['imu_specific_force_body'].copy())
        if orientation is not None:
            from scipy.spatial.transform import Rotation
            R=Rotation.from_quat(np.r_[state['base_quat'][1:],state['base_quat'][0]])
            gyro=R.inv().apply(state['base_ang'])
            state['base_quat'],state['base_ang']=orientation.update(gyro,state['imu_specific_force_body'],
                not a.standing_only and clock>=a.stand_prepare_seconds)
        if observer is not None:state=observer.update(state)
        if a.command_predict_ms:
            from hardware_condition_profile import predict_state
            state=predict_state(state,a.command_predict_ms*.001)
        if a.tracking_local_encoder:
            local_q,local_dq=noise.local_encoders if noise is not None else (truth['dof_pos'][6:16],truth['dof_vel'][6:16])
            state['local_encoder_q']=local_q;state['local_encoder_dq']=local_dq
            local_encoders.append(np.r_[local_q,local_dq])
        observed_states.append(np.r_[state['base_pos'],state['base_quat'],state['dof_pos'][6:16],
            state['base_vel'],state['base_ang'],state['dof_vel'][6:16]])
        if a.adaptive_static_load:torque_sensor_samples.append(state['motor_torque_sensor_Nm'].copy())
        if rpc is None:
            motion_clock=0. if motion_start is None else max(0.,clock-motion_start)
            if preparation is not None and motion_start is None:
                reference=preparation.sample(clock,getattr(ctl,'debug',None),state['contact'],
                    float(1-2*np.square(state['base_quat'][1:3]).sum()))
                motion_start=preparation.motion_start
            elif clock<a.stand_prepare_seconds:
                reference=(0,plan.com0.copy(),np.zeros(3),np.zeros(3),plan.feet0.copy(),np.zeros((2,3)),np.zeros((2,3)),[0,1])
            elif a.measured_transfer:
                reference=plan.sample(motion_clock+a.command_predict_ms*.001,state,getattr(ctl,'debug',None))
            else:
                reference=plan.sample(motion_clock+a.command_predict_ms*.001)
            if capture is not None and motion_start is not None and clock>=motion_start:
                reference=capture.sample(motion_clock+a.command_predict_ms*.001,reference,getattr(ctl,'debug',None))
            if split_transfer is not None and motion_start is not None and clock>=motion_start:
                reference=split_transfer.sample(motion_clock+a.command_predict_ms*.001,reference)
            if a.standing_only and motion_start is not None and clock>=motion_start:
                reference=(0,plan.com0.copy(),np.zeros(3),np.zeros(3),plan.feet0.copy(),np.zeros((2,3)),np.zeros((2,3)),[0,1])
            result=ctl.command(state,reference)
        else:
            remote_drive,result,reference,remote_debug,motion_start=rpc.command(state,clock)
            ctl.debug=remote_debug
            if a.adaptive_static_load:load_scale_samples.append(rpc.latest_load_scale)
        reference_samples.append(np.r_[reference[0],reference[1],reference[2],reference[3],
            np.asarray(reference[4]).reshape(-1),np.asarray(reference[5]).reshape(-1),
            np.asarray(reference[6]).reshape(-1),[k in reference[7] for k in range(2)]])
        debug=ctl.debug
        controller_diagnostics.append(np.r_[debug['phase'],debug['com'],debug['velocity'],
            debug['com_target'],[k in debug['stance'] for k in range(2)],
            debug['feet'].reshape(-1),debug['foot_targets'].reshape(-1)])
        controller_states.append(np.r_[qp,truth['base_vel'],truth['base_ang'],truth['dof_vel'][6:16]])
        sensor_proprio.append(np.r_[state['dof_pos'][6:16],state['dof_vel'][6:16],state['base_quat'],
            state['base_ang'],state['base_vel'],state['contact']])
        if a.torque_lead_ms and rpc is None:
            if previous_requested is not None:
                torque_slope=.5*torque_slope+.5*(result-previous_requested)/.005
            previous_requested=result.copy()
            result=result+np.clip(a.torque_lead_ms*.001*torque_slope,-2.,2.)
        if force_reference is not None:
            drive=force_reference.command(state,reference,result,measured=debug) if rpc is None else remote_drive
            requested_drives.append(drive.copy())
            requested_torques.append(result.copy())
            drive=hardware.delayed_command(drive)
            env.force_command=torch.as_tensor(drive,device=env.device,dtype=torch.float32)[None]
            # Effective local servo torque is generated from encoder feedback
            # inside the plant at 1 kHz; no world/root state reaches that loop.
            result=result*0
        elif hardware is not None:result=hardware.delayed_command(result)
        clock+=.005;callback_steps+=1
        return torch.tensor(result,device=env.device,dtype=torch.float32)[None]
    env.external_torque_controller=controller
    frames=[];writer=TraceWriter(out,1,cfg);block=0;steps=0;stop=False
    reason='time_limit';success=False;started=time.monotonic();max_sole_lift=0.;terminal_hold_started=False
    standing_stable_s=0.;standing_test_pass=False
    def request_stop(*_):
        nonlocal stop
        stop=True
    signal.signal(signal.SIGTERM,request_stop);signal.signal(signal.SIGINT,request_stop)
    live=None
    if a.live:
        from live_crossing_view import LiveCrossingView
        live=LiveCrossingView(env,purpose='模型控制越障（无训练）',
            control_log=out/'live_controls.jsonl',is_stopping=lambda:stop)
        live.update(1,0,1)
        if a.start_paused:live.toggle_pause()
    if a.video:env.camera.start_recording(save_to_filename=str(out/'execution.mp4'),fps=50)
    try:
        for i in range(maximum_steps):
            if stop or (live is not None and not live.before_step()):reason='operator_stop';break
            before=env.snapshot()
            pixels=None
            if a.video:
                rgb=np.asarray(env.camera.render(force_render=True)[0])[...,:3].astype(np.uint8)
                pixels=np.asarray(Image.fromarray(rgb).resize((224,224),Image.Resampling.LANCZOS))[None]
            proprio=torch.cat((env.state[4],env.state[5],env.state[1],env.state[3],
                               env.state[2],env.state[8].float()),-1).cpu().numpy()
            env.phase.fill_(int(plan.sample_feet(0. if motion_start is None else max(0.,clock-motion_start))[0]))
            if a.standing_only:env.phase.zero_()
            if a.measured_transfer:
                if plan.stage<8:
                    env.hold.zero_();env.required_hold_steps=1000000
                elif not terminal_hold_started:
                    env.hold.zero_();env.required_hold_steps=int(round(a.hold_seconds/.02));terminal_hold_started=True
            _,reward,done,info=env.step(torch.zeros((1,10),device=env.device))
            after=env.snapshot()
            record={**before,'next_qpos':after['qpos'],'next_qvel':after['qvel'],
                    'action':env.last['drive_command_substeps' if a.firmware_force else 'joint_torque_request_substeps'].flatten(1),
                    'reward':reward,**env.last}
            frame={k:v.detach().cpu().numpy() for k,v in record.items()}
            frame['controller_state_substeps']=np.asarray(controller_states,dtype=np.float32)[None]
            frame['controller_diagnostics_substeps']=np.asarray(controller_diagnostics,dtype=np.float32)[None]
            frame['sensor_proprio_substeps']=np.asarray(sensor_proprio,dtype=np.float32)[None]
            frame['controller_observed_state_substeps']=np.asarray(observed_states,dtype=np.float64)[None]
            if a.adaptive_static_load:
                frame['motor_torque_sensor_substeps']=np.asarray(torque_sensor_samples,dtype=np.float64)[None]
                frame['estimated_load_scale_substeps']=np.asarray(load_scale_samples,dtype=np.float64)[None]
                torque_sensor_samples.clear();load_scale_samples.clear()
            frame['controller_reference_substeps']=np.asarray(reference_samples,dtype=np.float64)[None]
            if a.firmware_force:
                frame['controller_requested_torque_substeps']=np.asarray(requested_torques,dtype=np.float64)[None]
                frame['controller_requested_drive_substeps']=np.asarray(requested_drives,dtype=np.float64)[None]
                requested_torques.clear();requested_drives.clear()
            reference_samples.clear()
            if accelerometer is not None:
                frame['imu_specific_force_body_substeps']=np.asarray(imu_samples,dtype=np.float32)[None]
                imu_samples.clear()
            if a.tracking_local_encoder:
                frame['local_motor_encoder_substeps']=np.asarray(local_encoders,dtype=np.float32)[None]
                local_encoders.clear()
            controller_states.clear()
            controller_diagnostics.clear()
            observed_states.clear()
            frame['proprio']=proprio if noise is None and observer is None and hardware is None else np.asarray(sensor_proprio[:1],dtype=np.float32)
            if noise is not None or observer is not None or hardware is not None:frame['ground_truth_proprio']=proprio
            sensor_proprio.clear()
            if pixels is not None:frame['pixels']=pixels
            frames.append(frame)
            steps+=1
            if live is not None:live.update(1,steps,1)
            lo,_,_=env.geometry();max_sole_lift=max(max_sole_lift,float(lo[:,:,2].max()))
            if len(frames)>=100:
                block+=1;writer.block(block,frames,[]);frames=[]
            if i%25==0:
                print(json.dumps(dict(step=steps,time_s=clock,phase=ctl.debug['phase'],
                    com=np.asarray(ctl.debug['com']).round(4).tolist(),
                    target=np.asarray(ctl.debug['com_target']).round(4).tolist(),
                    feet=env.state[6][0].cpu().numpy().round(4).tolist(),
                    hit=bool(env.hit[0]),peak_current=info['max_current'])),flush=True)
            if bool(done[0]):
                success=bool(env.last['success'][0]);reason='strict_success' if success else f'outcome_{int(env.last["outcome"][0])}'
                break
            if bool(env.hit[0]):reason='obstacle_contact';break
            if a.standing_only:
                steady=(float(1-2*env.state[1][0,1:3].square().sum())>.98
                    and float(env.state[2][0].norm())<.05 and bool(env.state[8][0].all()))
                standing_stable_s=standing_stable_s+.02 if steady else 0.
                if clock>=a.standing_test_seconds:
                    standing_test_pass=standing_stable_s>=2. and motion_start is not None
                    reason='standing_test_pass' if standing_test_pass else 'standing_test_unstable';break
            if motion_start is not None and clock>motion_start+max(plan.ends[-1]+2.,plan.ends[3]+a.hold_seconds+2.):break
    except Exception as exc:
        reason=repr(exc)
        print('CONTROLLER_STOP '+reason,flush=True)
    finally:
        if frames:block+=1;writer.block(block,frames,[])
        result=dict(strict_success=success,reason=reason,control_steps=steps,wbc_updates=callback_steps,
            seconds_simulated=steps*.02,wall_seconds=time.monotonic()-started,
            final_base=env.state[0][0].cpu().tolist(),final_feet=env.state[6][0].cpu().tolist(),
            max_sole_lift_m=max_sole_lift,obstacle_contact=bool(env.hit[0]),
            collision_links=[link.name for i,link in enumerate(env.robot.links)
                if 'obstacle_contact_links' in env.last and bool(env.last['obstacle_contact_links'][0,i])],
            actuator_guard_fault=bool(env.last.get('actuator_operating_guard_fault',torch.zeros(1))[0]),
            final_base_velocity=env.state[2][0].cpu().tolist(),
            final_body_up=float(1-2*(env.state[1][0,1:3].square().sum())),
            controller=cfg['controller'],learning=False,hardware_qualified=False)
        if a.standing_only:result.update(standing_only=True,standing_test_pass=standing_test_pass,standing_stable_s=standing_stable_s)
        if rpc is not None:
            np.save(out/'controller_rpc_timing.npy',np.asarray(rpc.timings));rpc.close();rpc_stderr.close()
        if hardware is not None:
            np.save(out/'command_timing.npy',np.asarray(hardware.command_log))
        if a.measured_transfer:write_json(out/'support_events.json',dict(stage=plan.stage,events=plan.events))
        if preparation is not None:
            write_json(out/'preparation.json',dict(target=preparation.target.tolist(),
                motion_start=motion_start,events=preparation.events))
        write_json(out/'result.json',result);print(json.dumps(result),flush=True)
        if a.video:env.camera.stop_recording()
        if live is not None:
            live.next_frame=0.
            live.update(1,steps,1)
            live.heading.configure(text=f'严格越障成功 · 双脚越过并站稳 {a.hold_seconds:g} 秒' if success else '试验已停止：'+reason)
            live.finish(hold=True)
    return env


def build_parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--height',type=float,default=.01)
    p.add_argument('--center',type=float,default=.10)
    p.add_argument('--thickness',type=float,default=.02)
    p.add_argument('--body-height',type=float,default=.4)
    p.add_argument('--initial-native-pose',type=Path,help='Original onboard DH initial pose JSON; align soles once before physics')
    p.add_argument('--no-obstacle',action='store_true',help='Execute the crossing motion over empty floor; virtual goal unchanged')
    p.add_argument('--persistent-qp',action='store_true',help='Reuse QP workspace; alternative numerical solver requiring requalification')
    p.add_argument('--measured-transfer',action='store_true',help='Gate each lift on measured support and touchdown, without a fixed walking clock')
    p.add_argument('--motion-com-height',type=float,default=.345)
    p.add_argument('--plant-mass-scale',type=float,default=1.,help='Plant-only uniform mass/inertia perturbation; controller remains nominal')
    p.add_argument('--controller-mass-scale',type=float,default=1.,help='Controller-only uniform mass/inertia assumption, not a measured weight')
    p.add_argument('--com-integral-gain',type=float,default=0.,help='Bounded COM reference integral, experimental')
    p.add_argument('--vertical-com-integral',action='store_true',help='Restrict bounded COM integral to height, preserving dynamic lateral preview')
    p.add_argument('--prepare-position-tolerance',type=float,default=.012)
    p.add_argument('--support-tolerance',type=float,default=.012)
    p.add_argument('--support-velocity-limit',type=float,default=.06)
    p.add_argument('--follow-support',action='store_true',help='Update support COM target using measured support-foot position')
    p.add_argument('--split-forward-transfer',action='store_true',help='Advance body during double support, retaining dynamic lateral preview')
    p.add_argument('--swing-forward-fraction',type=float,default=0.)
    p.add_argument('--capture-max-correction',type=float,default=.045)
    p.add_argument('--capture-minimum-first-y',type=float,default=.055)
    p.add_argument('--adaptive-foot-width',action='store_true',help='Permit measured capture correction while retaining >=45mm ankle spacing')
    p.add_argument('--contact-landing-ik',action='store_true',help='Continue native ankle IK for scheduled touchdown until measured contact')
    p.add_argument('--prepare-motion-stance',action='store_true',help='Smoothly prepare COM from original native stance, then require measured stability')
    p.add_argument('--prepare-com-x',type=float,default=0.)
    p.add_argument('--prepare-transition-seconds',type=float,default=2.)
    p.add_argument('--native-orientation',action='store_true',help='Use native 500 Hz raw-IMU orientation equations, no true fused attitude feedback')
    p.add_argument('--adaptive-static-load',action='store_true',help='Estimate effective gravity load using quiet motor-current/encoder/IMU samples')
    p.add_argument('--controller-rpc',type=Path,help='JSON argv for computation-only CPU server; simulated motor plant remains local')
    p.add_argument('--firmware-force',action='store_true',help='Model measured original BEAR force gains at 1 kHz with ankle IK compensation')
    p.add_argument('--whole-body-ik',action='store_true',help='Experimental estimated COM/foot IK impedance in native motor coordinates')
    p.add_argument('--ik-kp',type=float,default=10.)
    p.add_argument('--ik-kd',type=float,default=.5)
    p.add_argument('--standing-only',action='store_true',help='Stationary qualification only; never counts as a crossing')
    p.add_argument('--standing-test-seconds',type=float,default=10.)
    p.add_argument('--swing',type=float,default=.4)
    p.add_argument('--second-swing',type=float,default=None)
    p.add_argument('--transfer',type=float,default=.8)
    p.add_argument('--middle',type=float,default=.15)
    p.add_argument('--landing-margin',type=float,default=.10)
    p.add_argument('--clearance',type=float,default=.025)
    p.add_argument('--swing-profile',choices=['plateau','cycloid'],default='plateau')
    p.add_argument('--x-delay',type=float,default=0.,help='Hold horizontal swing until this fraction of swing time')
    p.add_argument('--cop-outward-bias',type=float,default=0.,help='LIP support-line calibration in metres; does not alter physics')
    p.add_argument('--settle-forward-bias',type=float,default=0.)
    p.add_argument('--friction',type=float,default=.85)
    p.add_argument('--seed',type=int,default=13)
    p.add_argument('--randomize',action='store_true')
    p.add_argument('--attitude-scale',type=float,default=.5)
    p.add_argument('--com-weight',type=float,default=1.)
    p.add_argument('--com-damping-scale',type=float,default=1.)
    p.add_argument('--swing-weight',type=float,default=100.)
    p.add_argument('--stance-weight',type=float,default=1000.)
    p.add_argument('--foot-attitude-weight',type=float,default=1.,help='Second swing foot pitch/yaw task weight')
    p.add_argument('--predictive-speed-limit',type=float,default=0.,help='Optional motor-speed prediction limit in rad/s, 40ms horizon')
    p.add_argument('--landing-priority',action='store_true',help='Increase second-foot tracking priority near touchdown')
    p.add_argument('--hip-yaw-weight',type=float,default=0.,help='Hip yaw hold objective weight; physical leg torque only')
    p.add_argument('--posture-weight',type=float,default=0.,help='Low-priority joint posture and velocity damping')
    p.add_argument('--mesh-contacts',action='store_true',help='Use low sole mesh points for WBC contact geometry')
    p.add_argument('--stance-orientation-weight',type=float,default=0.,help='Stance foot pitch/yaw restoring task weight')
    p.add_argument('--tracking-reference',type=Path,default=None,help='Verified physics episode used as a joint/IMU reference')
    p.add_argument('--tracking-lqr',action='store_true')
    p.add_argument('--lqr-effort',type=float,default=1.)
    p.add_argument('--lqr-gain-scale',type=float,default=1.)
    p.add_argument('--tracking-kp',type=float,default=40.)
    p.add_argument('--tracking-kd',type=float,default=1.)
    p.add_argument('--tracking-ki',type=float,default=0.)
    p.add_argument('--tracking-motor-pid',action='store_true',help='Track in original BEAR motor coordinates')
    p.add_argument('--tracking-local-encoder',action='store_true',help='Separate noisy local motor feedback from delayed host/IMU feedback; approximate 200Hz local servo')
    p.add_argument('--tracking-joint-scaling',action='store_true',help='Lower gains on light yaw/ankle modes')
    p.add_argument('--tracking-stiff-hips',action='store_true',help='Higher hip differential gains with low yaw/ankle bandwidth')
    p.add_argument('--tracking-com-kp',type=float,default=0.)
    p.add_argument('--tracking-com-kd',type=float,default=0.)
    p.add_argument('--tracking-hip-multiplier',type=float,default=1.)
    p.add_argument('--tracking-com-acc-limit',type=float,default=1.5)
    p.add_argument('--imu-balance-kp',type=float,default=8.)
    p.add_argument('--imu-balance-kd',type=float,default=1.)
    p.add_argument('--hold-seconds',type=float,default=1.)
    p.add_argument('--contact-aware',action='store_true')
    p.add_argument('--stance-kp',type=float,default=0.)
    p.add_argument('--hard-contact',action='store_true',help='Hard no-slip acceleration constraints inside WBC only')
    p.add_argument('--capture-gain',type=float,default=0.,help='Measured DCM-error gain for first landing adjustment')
    p.add_argument('--first-capture-bias',type=float,default=0.,help='First landing lateral feedforward calibration in metres')
    p.add_argument('--capture-adapt-start',type=float,default=.45,help='Earliest swing fraction for landing adjustment')
    p.add_argument('--second-capture-gain',type=float,default=0.,help='Measured DCM-error gain for second landing adjustment')
    p.add_argument('--early-capture',action='store_true',help='Begin forward settling before touchdown; latch a bounded capture target')
    p.add_argument('--noise-level',type=float,default=0.,help='Scale assumed feedback and motor perturbations; 1 is baseline stress')
    p.add_argument('--motor-noise-level',type=float,default=None,help='Override only the actuator perturbation scale')
    p.add_argument('--feedback-delay-steps',type=int,default=0,help='5ms feedback-delay increments')
    p.add_argument('--predict-feedback',action='store_true',help='Predict delayed feedback to current time using measured velocities')
    p.add_argument('--contact-estimator',action='store_true',help='Estimate base position/velocity from IMU, encoders and contact geometry')
    p.add_argument('--hardware-profile',type=Path,default=None,help='Measured hardware constraints and documented simulation assumptions')
    p.add_argument('--motor-response-ms',type=float,default=10.,help='Assumed current-loop response, not identified by passive measurements')
    p.add_argument('--local-motor-damping',type=float,default=0.,help='Candidate local BEAR damping Nm per rad/s on ankle and 20percent yaw; not hardware calibrated')
    p.add_argument('--stand-prepare-seconds',type=float,default=0.,help='Physical two-foot standing before preview starts; motor torques only')
    p.add_argument('--inertial-estimator',action='store_true',help='Use interval-mean accelerometer and contact-anchored velocity/position')
    p.add_argument('--inertial-velocity-tau',type=float,default=.1,help='Contact velocity correction time constant seconds')
    p.add_argument('--accel-bias-std',type=float,default=.01,help='Assumed residual accelerometer calibration bias standard deviation m/s2')
    p.add_argument('--stand-recenter-seconds',type=float,default=0.,help='C2 COM recenter after two-foot landing and low speed; zero disables')
    p.add_argument('--torque-lead-ms',type=float,default=0.,help='Bounded filtered torque-rate feedforward for current-loop and command lag')
    p.add_argument('--native-velocity-lead',type=float,default=0.,help='Bounded lead compensation of known native encoder velocity IIR')
    p.add_argument('--command-predict-ms',type=float,default=0.,help='Observed-state prediction horizon for command latency compensation')
    p.add_argument('--video',action='store_true')
    p.add_argument('--live',action='store_true')
    p.add_argument('--start-paused',action='store_true')
    return p


if __name__=='__main__':main(build_parser().parse_args())
