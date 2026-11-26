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
    write_json(out/'config.json',cfg)
    write_json(out/'process.json',dict(pid=os.getpid(),started_unix=time.time()))
    source=out/'source';source.mkdir();hashes={}
    for name in ('model_based_crossing.py','run_model_crossing.py','crossing_verified_env.py',
                 'rl_crossing_noarm_env.py','koala_actuator.py','bruce_expert.py','qualification.py',
                 'crossing_robustness.py','crossing_contact_estimator.py','trajectory_crossing_controller.py','crossing_lqr.py'):
        p=Path(__file__).with_name(name);shutil.copy2(p,source/name);hashes[name]=hashlib.sha256(p.read_bytes()).hexdigest()
    write_json(out/'source_manifest.json',hashes)
    signature=(a.height,a.center,a.thickness,a.body_height,a.friction,bool(a.video or a.live))
    if reuse_env is None:
        env=VerifiedCrossingEnv(n_envs=1,height=a.height,center=a.center,thickness=a.thickness,
            body_height=a.body_height,friction=a.friction,seed=a.seed,max_steps=400,
            randomize=a.randomize,motor_realism=True,camera=a.video or a.live,
            render_env_idx=0 if a.video or a.live else None)
        env.crossing_signature=signature
    else:
        env=reuse_env
        if env.crossing_signature!=signature:raise ValueError('Scene settings changed; create a new environment')
        torch.manual_seed(a.seed);np.random.seed(a.seed)
        env.randomize=a.randomize
        env.reset(torch.arange(1,device=env.device));env.observe()
    env.required_hold_steps=int(round(a.hold_seconds/.02))
    env.actuators.response_time_s=.010;env.actuators.torque_gain=1.
    env.actuators.torque_noise_std=0.;env.actuators.torque_bias=0.
    noise=None;motor_level=a.noise_level if a.motor_noise_level is None else a.motor_noise_level
    if a.noise_level or motor_level or a.feedback_delay_steps:
        from crossing_robustness import FeedbackNoise
        noise=FeedbackNoise(a.seed+10000,a.noise_level,a.feedback_delay_steps)
        motor_noise=env.actuators.configure_perturbations(a.seed+20000,motor_level) if motor_level else {'enabled':False}
        write_json(out/'perturbations.json',dict(feedback=noise.config,motor=motor_noise,
                   hardware_calibrated=False,truth_used_only_for_evaluation=False,
                   limitation='Controller uses perturbed simulator fused-state outputs; real state estimator not yet qualified'))
    row=env.row.copy();row[:3]=env.state[0][0].cpu().numpy()
    row[6:16]=env.state[4][0].cpu().numpy()
    ctl=WalkingWBC(row,attitude_scale=a.attitude_scale,com_weight=a.com_weight,
                   swing_weight=a.swing_weight,stance_weight=a.stance_weight,
                   contact_aware=a.contact_aware,stance_kp=a.stance_kp,hard_contact=a.hard_contact,
                   foot_attitude_weight=a.foot_attitude_weight,predictive_speed_limit=a.predictive_speed_limit,
                   landing_priority=a.landing_priority,hip_yaw_weight=a.hip_yaw_weight,
                   posture_weight=a.posture_weight,mesh_contacts=a.mesh_contacts,
                   stance_orientation_weight=a.stance_orientation_weight,com_damping_scale=a.com_damping_scale)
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
    plan=CrossingPlan(ctl.com0,ctl.feet0,far=a.center+a.thickness/2,height=a.height,
                      swing=a.swing,transfer=a.transfer,middle=a.middle,
                      landing_margin=a.landing_margin,clearance=a.clearance,
                      settle_forward_bias=a.settle_forward_bias,
                      swing_profile=a.swing_profile,x_delay=a.x_delay,
                      cop_outward_bias=a.cop_outward_bias,second_swing=a.second_swing)
    np.savez(out/'plan.npz',lip_state=plan.solution,feet0=plan.feet0,feet1=plan.feet1,
             feet2=plan.feet2,ends_s=plan.ends,com0=plan.com0,dt=plan.dt)
    write_json(out/'plan_validation.json',dict(solver_residual=plan.residual,duration_s=float(plan.ends[-1])))
    capture=CaptureLanding(plan,a.capture_gain,a.second_capture_gain,a.early_capture,
        a.first_capture_bias,a.capture_adapt_start) if a.capture_gain or a.second_capture_gain or a.early_capture else None
    observer=None
    if a.contact_estimator:
        from crossing_contact_estimator import ContactEstimator
        from rl_crossing_noarm_env import NOARM_URDF
        observer=ContactEstimator(ctl.model,ctl.q0,NOARM_URDF)
        write_json(out/'state_estimator.json',dict(kind='rolling contact kinematics + IMU fused attitude/rate',
            live_base_position_velocity_truth_used=False,initial_alignment='initial calibrated standing pose',
            raw_imu_integration_qualified=False,hardware_qualified=False))
    clock=0.;callback_steps=0;controller_states=[];controller_diagnostics=[];sensor_proprio=[];observed_states=[];local_encoders=[]
    def controller():
        nonlocal clock,callback_steps
        qp=env.robot.get_qpos()[0].cpu().numpy()
        state=dict(base_pos=qp[:3],base_quat=qp[3:7],
            base_vel=env.robot.get_links_vel(links_idx_local=[0])[0,0].cpu().numpy(),
            base_ang=env.robot.get_links_ang(links_idx_local=[0])[0,0].cpu().numpy(),
            dof_pos=env.robot.get_dofs_position()[0].cpu().numpy(),
            dof_vel=env.robot.get_dofs_velocity()[0].cpu().numpy(),
            contact=(env.robot.get_links_net_contact_force()[0,env.foot_ids,2]>3).cpu().numpy())
        truth=state
        if noise is not None:state=noise.apply(truth)
        if noise is not None and a.predict_feedback:state=noise.predict(state)
        if observer is not None:state=observer.update(state)
        if a.tracking_local_encoder:
            local_q,local_dq=noise.local_encoders if noise is not None else (truth['dof_pos'][6:16],truth['dof_vel'][6:16])
            state['local_encoder_q']=local_q;state['local_encoder_dq']=local_dq
            local_encoders.append(np.r_[local_q,local_dq])
        observed_states.append(np.r_[state['base_pos'],state['base_quat'],state['dof_pos'][6:16],
            state['base_vel'],state['base_ang'],state['dof_vel'][6:16]])
        reference=plan.sample(clock)
        if capture is not None:reference=capture.sample(clock,reference,getattr(ctl,'debug',None))
        result=ctl.command(state,reference)
        debug=ctl.debug
        controller_diagnostics.append(np.r_[debug['phase'],debug['com'],debug['velocity'],
            debug['com_target'],[k in debug['stance'] for k in range(2)],
            debug['feet'].reshape(-1),debug['foot_targets'].reshape(-1)])
        controller_states.append(np.r_[qp,truth['base_vel'],truth['base_ang'],truth['dof_vel'][6:16]])
        sensor_proprio.append(np.r_[state['dof_pos'][6:16],state['dof_vel'][6:16],state['base_quat'],
            state['base_ang'],state['base_vel'],state['contact']])
        clock+=.005;callback_steps+=1
        return torch.tensor(result,device=env.device,dtype=torch.float32)[None]
    env.external_torque_controller=controller
    frames=[];writer=TraceWriter(out,1,cfg);block=0;steps=0;stop=False
    reason='time_limit';success=False;started=time.monotonic();max_sole_lift=0.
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
        for i in range(400):
            if stop or (live is not None and not live.before_step()):reason='operator_stop';break
            before=env.snapshot()
            pixels=None
            if a.video:
                rgb=np.asarray(env.camera.render(force_render=True)[0])[...,:3].astype(np.uint8)
                pixels=np.asarray(Image.fromarray(rgb).resize((224,224),Image.Resampling.LANCZOS))[None]
            proprio=torch.cat((env.state[4],env.state[5],env.state[1],env.state[3],
                               env.state[2],env.state[8].float()),-1).cpu().numpy()
            env.phase.fill_(int(plan.sample_feet(clock)[0]))
            _,reward,done,info=env.step(torch.zeros((1,10),device=env.device))
            after=env.snapshot()
            record={**before,'next_qpos':after['qpos'],'next_qvel':after['qvel'],
                    'action':env.last['joint_torque_request_substeps'].flatten(1),
                    'reward':reward,**env.last}
            frame={k:v.detach().cpu().numpy() for k,v in record.items()}
            frame['controller_state_substeps']=np.asarray(controller_states,dtype=np.float32)[None]
            frame['controller_diagnostics_substeps']=np.asarray(controller_diagnostics,dtype=np.float32)[None]
            frame['sensor_proprio_substeps']=np.asarray(sensor_proprio,dtype=np.float32)[None]
            frame['controller_observed_state_substeps']=np.asarray(observed_states,dtype=np.float32)[None]
            if a.tracking_local_encoder:
                frame['local_motor_encoder_substeps']=np.asarray(local_encoders,dtype=np.float32)[None]
                local_encoders.clear()
            controller_states.clear()
            controller_diagnostics.clear()
            observed_states.clear()
            frame['proprio']=proprio if noise is None and observer is None else np.asarray(sensor_proprio[:1],dtype=np.float32)
            if noise is not None or observer is not None:frame['ground_truth_proprio']=proprio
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
            if clock>max(plan.ends[-1]+2.,plan.ends[3]+a.hold_seconds+2.):break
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
    p.add_argument('--video',action='store_true')
    p.add_argument('--live',action='store_true')
    p.add_argument('--start-paused',action='store_true')
    return p


if __name__=='__main__':main(build_parser().parse_args())
