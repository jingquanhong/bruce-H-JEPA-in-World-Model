"""Onboard 200 Hz worker: default read-only; explicit supervised activation.

The supervisor owns motor enable. No SSH dependence, no remote per-tick input.
One bounded crossing request per process; afterwards maintain double support.
"""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
import argparse
from pathlib import Path
import json
import signal
import sys
import time
import fcntl
import numpy as np


def atomic(path, value):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value));tmp.replace(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder',type=Path,required=True)
    p.add_argument('--repo',type=Path,required=True)
    p.add_argument('--seconds',type=float,default=10.)
    p.add_argument('--allow-actuation',action='store_true')
    p.add_argument('--replay-check',action='store_true',help='Read live sensors for timing, control saved simulation feedback, never actuate')
    a=p.parse_args();root=Path(__file__).resolve().parent
    if a.replay_check and a.allow_actuation:raise ValueError('Replay check cannot actuate')
    sys.path.append(str(a.repo))
    os.environ['BRUCE_URDF']=str(root/'assets/urdf/bruce_no_arms.urdf')
    import Startups.memory_manager as mm
    from five_cm_crossing_core import FiveCmCrossingCore
    from crossing_hardware_feedback import HardwareFeedback
    from bruce_hardware_frames import (native_jacobian, NATIVE_DH_TO_BEAR,
        NATIVE_BEAR_TO_DH, MOTOR_TO_DH_OFFSET)
    from scipy.spatial.transform import Rotation
    from motor_exchange_recorder import DTYPE as MOTOR_SENSOR_DTYPE
    profile=json.loads((root/'profile.json').read_text())
    with np.load(root/'recorded_feedback.npz') as archive:
        recorded={key:archive[key] for key in archive.files}
    row=recorded['initial_row']
    controller=FiveCmCrossingCore(row,profile)
    # Construct the active controller ahead of time, while motors are still
    # held by the supervisor in position mode. No QP planning at handover.
    activation_controller=FiveCmCrossingCore(row,profile)
    vertices=np.load(root/'sole_vertices.npz')
    feedback=HardwareFeedback(controller,[vertices['right'],vertices['left']],
        mm.ESTIMATOR_STATE.get()['body_rot_matrix'])
    stop=[False]
    for sig in (signal.SIGTERM,signal.SIGINT):
        signal.signal(sig,lambda *_:stop.__setitem__(0,True))
    a.folder.mkdir(exist_ok=True)
    if a.allow_actuation:
        mm.THREAD_STATE.set({'low_level':np.ones(1)},opt='only')
    previous_mode='shadow';cross_start=None;active_since=None
    start=time.monotonic();deadline=start;last=start;warm=0
    durations=[];work_durations=[];rows=[];last_publish=0.;overruns=0;burst=np.zeros(10)
    section_samples=[];replay_origin=None;replay_time=None
    dose=np.zeros(10);error=None;stable_since=None
    motor_snapshot=None;last_motor_read=0.;initial_motor=None
    previous_est_stamp=None;last_est_change=start
    live_sensor_file=(a.folder/'motor-live.bin').open('rb')
    live_sensor=np.memmap(live_sensor_file,dtype=MOTOR_SENSOR_DTYPE,mode='r',shape=(1,));sensor_copy=None
    telemetry=(a.folder/'wbc-telemetry.jsonl').open('w')
    try:
        while not stop[0]:
            now=time.monotonic();dt=now-last if warm else .005;last=now
            if not a.allow_actuation and now-start>=a.seconds:break
            if (a.folder/'operator-stop').exists():break
            if a.allow_actuation and time.time()-(a.folder/'heartbeat').stat().st_mtime>1:
                raise RuntimeError('Local supervisor heartbeat stale')
            tick=time.perf_counter()
            section_marks=[tick]
            leg=mm.LEG_STATE.get();est=mm.ESTIMATOR_STATE.get();sense=mm.SENSE_STATE.get()
            section_marks.append(time.perf_counter())
            est_stamp=float(est['time_stamp'][0])
            if est_stamp!=previous_est_stamp:previous_est_stamp=est_stamp;last_est_change=now
            if now-last_est_change>.05:raise RuntimeError('Native estimator timestamp has stopped advancing')
            if now-last_motor_read>.02:
                motor_snapshot=json.loads((a.folder/'motor-latest.json').read_text())
                last_motor_read=now
            wall_now=time.time()
            source_ages={name:wall_now-float(data['time_stamp'][0])
                         for name,data in (('leg',leg),('sense',sense))}
            if any(not np.isfinite(age) or age>.05 or age<-.02 for age in source_ages.values()):
                atomic(a.folder/'stale-feedback.json',dict(monotonic=time.monotonic(),
                    wall_time=wall_now,age_s=source_ages,
                    source_timestamps={name:float(data['time_stamp'][0])
                        for name,data in (('leg',leg),('sense',sense))},
                    estimator_unchanged_s=now-last_est_change))
                raise RuntimeError('Sensor freshness guard: '+json.dumps(source_ages))
            required_est={k:est[k] for k in ('time_stamp','body_rot_matrix','body_ang_rate')}
            if not all(np.isfinite(x).all() for d in (leg,required_est,sense) for x in d.values()):
                raise RuntimeError('Nonfinite sensor feedback')
            state=feedback.update(leg,est,sense,max(.001,min(dt,.01)))
            section_marks.append(time.perf_counter())
            try:fcntl.flock(live_sensor_file,fcntl.LOCK_SH|fcntl.LOCK_NB)
            except BlockingIOError:pass
            else:
                try:sensor_copy=live_sensor[0].copy()
                finally:fcntl.flock(live_sensor_file,fcntl.LOCK_UN)
            if sensor_copy is not None and sensor_copy['sequence']>=0 and sensor_copy['valid'].all():
                state['motor_torque_sensor_Nm']=.35*sensor_copy['iq_A'].astype(float)
            if a.allow_actuation and profile.get('adaptive_static_load',False):
                if sensor_copy is None or time.monotonic_ns()-int(sensor_copy['read_end_monotonic_ns'])>50_000_000:
                    raise RuntimeError('Motor current sensor stale during adaptive-load control')
            replay_time=None
            if a.replay_check:
                if replay_origin is None and (a.folder/'recording/camera-ready').exists():
                    replay_origin=warm;controller=activation_controller
                index=min(0 if replay_origin is None else warm-replay_origin,len(recorded['state'])-1);r=recorded['state'][index]
                state=dict(base_pos=r[:3],base_quat=r[3:7],base_vel=r[17:20],base_ang=r[20:23],
                    dof_pos=np.r_[np.zeros(6),r[7:17]],dof_vel=np.r_[np.zeros(6),r[23:33]],contact=recorded['contacts'][index])
                if 'motor_torque_sensor' in recorded:state['motor_torque_sensor_Nm']=recorded['motor_torque_sensor'][index]
                replay_time=index*.005
            if warm and dt>.015:overruns+=1
            else:overruns=0
            active=a.allow_actuation and (a.folder/'activate').exists()
            if active and overruns>=2:raise RuntimeError('Repeated control periods above 15 ms')
            mode='balance' if active else 'shadow'
            tilt=float(np.degrees(np.arccos(np.clip(est['body_rot_matrix'][2,2],-1,1))))
            posture_error=float(np.max(np.abs(state['dof_pos'][6:16]-row[6:16])))
            stable=(tilt<8 and np.all(state['contact']) and
                    np.linalg.norm(state['base_vel'][:2])<.08)
            stable_since=(now if stable_since is None else stable_since) if stable else None
            if active and active_since is None:
                if stable_since is None or now-stable_since<1 or posture_error>.1:
                    raise RuntimeError('Activation requires aligned pose and stable double support for 1 s')
                if warm<100 or np.percentile(work_durations[-100:] or durations[-100:],95)>4.5:
                    raise RuntimeError('Live controller did not meet 200 Hz timing gate')
                # Suspended initialization and operator placement are not
                # odometry. Align the frame and contact anchors only here,
                # using the verified grounded pose and current IMU heading.
                controller=activation_controller
                feedback=HardwareFeedback(controller,[vertices['right'],vertices['left']],
                    est['body_rot_matrix'])
                state=feedback.update(leg,est,sense,.005)
                active_since=now
                controller.previous=None;controller.slope[:]=0
                if now-motor_snapshot['monotonic']>.1:
                    raise RuntimeError('Motor telemetry stale before transfer')
                iq_index=motor_snapshot['read_registers'].index('present_iq')
                initial_motor=.35*np.array([x[0][iq_index] for x in motor_snapshot['values']])
                if (a.folder/'cross-on-activation').exists():
                    camera=a.folder/'recording/camera-state.json'
                    if not camera.exists() or time.monotonic_ns()-json.loads(camera.read_text())['monotonic_ns']>1e9:
                        raise RuntimeError('One-shot activation requires live RGB recording')
                    cross_start=now;dose[:]=0
                    (a.folder/'cross-on-activation').rename(a.folder/'cross-consumed')
            sent_monotonic_ns=None
            if active:
                if tilt>20:raise RuntimeError('Body tilt exceeds 20 degrees')
                if now-motor_snapshot['monotonic']>.1:
                    raise RuntimeError('Motor telemetry stale')
                if not 14.5<=float(leg['voltage'][0])<=16.8:raise RuntimeError('Measured battery voltage out of operating range')
                if float(leg['temperature'][0])>65:raise RuntimeError('Motor winding temperature above 65 C')
            request=a.folder/'cross-once'
            if active and request.exists() and cross_start is None:
                atomic(a.folder/'request-rejected.json',{'reason':'Qualified one-shot begins at grounded activation; use CLI start then go'})
                request.unlink()
            elapsed=0. if cross_start is None else now-cross_start
            if cross_start is not None:
                mode='preparing_crossing' if controller.motion_start is None else (
                    'crossing' if elapsed-controller.motion_start<controller.plan.ends[3] else 'landing_balance')
            section_marks.append(time.perf_counter())
            drive=controller.command(state,elapsed if replay_time is None else replay_time,
                hold=cross_start is None and replay_time is None)
            section_marks.append(time.perf_counter())
            requested_drive=drive.copy()
            centered_goal=drive[10:20].copy();centered_goal[[0,5]]-=np.pi/2
            goal_limits=np.full(10,2.98);goal_limits[[0,5]]=np.pi/2-.02
            if active and np.any(np.abs(centered_goal)>goal_limits):
                raise RuntimeError('Native force position goal violates motor operating bounds')
            motor=drive[:10].copy()
            if active and now-active_since<.3:
                u=np.clip((now-active_since)/.3,0,1)
                blend=u**3*(10-15*u+6*u*u)
                motor=initial_motor*(1-blend)+motor*blend
            # Motor guards use current encoder feedback, not predicted angles.
            raw_mq=NATIVE_DH_TO_BEAR@(leg['joint_positions']-MOTOR_TO_DH_OFFSET)
            mq=raw_mq.copy();mq[[0,5]]-=np.pi/2
            mv=NATIVE_DH_TO_BEAR@leg['joint_velocities']
            limits=np.full(10,3.);limits[[0,5]]=np.pi/2
            v_index=motor_snapshot['read_registers'].index('input_voltage')
            voltage=min(x[0][v_index] for x in motor_snapshot['values'] if x is not None)
            if active and not 14.5<=voltage<=16.8:
                raise RuntimeError('Live motor-bus voltage out of range')
            speed0=27.3*max(voltage,12)*2*np.pi/60
            servo=.35*(10.*(drive[10:20]-raw_mq)+(drive[20:30]-mv))
            total=motor+servo
            caps=np.where(total*mv>0,10.46*np.maximum(0,1-np.abs(mv)/speed0),10.46)
            caps=np.minimum(caps,np.where(burst>=1.5,3.5,10.46))
            crossing_finished=(cross_start is not None and controller.motion_start is not None and
                elapsed>controller.motion_start+controller.plan.ends[-1]+profile['hold_seconds'])
            if active and active_since is not None and now-active_since>8 and (cross_start is None or crossing_finished):
                caps=np.minimum(caps,3.5)
            if active:
                if np.any(np.abs(mq)>limits-.02):raise RuntimeError('Motor angle operating guard')
                if np.any(np.abs(mv)>10):raise RuntimeError('Motor speed operating guard')
                if dt>.015:raise RuntimeError('Active control cycle missed 15 ms deadline')
                total=np.clip(total,-caps,caps)
                motor=total-servo
                burst+=dt*(np.abs(total)>3.5);dose+=dt*total*total
                # Match the trial energy guard for the crossing interval;
                # standing uses measured winding temperature plus 3.5 Nm cap.
                if cross_start is not None and not crossing_finished and np.any(dose>10.46**2*1.5):
                    raise RuntimeError('Trial motor I-squared-time operating guard')
                # No second writer exists during active mode. Supervisor
                # enabled position holding first; this worker never enables.
                goals=drive[10:20].copy()
                mm.LEG_COMMAND.set({'BEAR_mode':np.array([3.]),
                    'goal_torques':NATIVE_DH_TO_BEAR.T@motor,
                    'goal_positions':NATIVE_BEAR_TO_DH@goals+MOTOR_TO_DH_OFFSET,
                    'goal_velocities':NATIVE_BEAR_TO_DH@drive[20:30],
                    'time_stamp':np.array([time.time()])},opt='only')
                sent_monotonic_ns=time.monotonic_ns()
                native_phase=1 if controller.phase==1 else 2 if controller.phase==3 else 0
                moving=(cross_start is not None and elapsed>=profile['stand_prepare_seconds'] and not crossing_finished)
                mm.PLANNER_COMMAND.set({'mode':np.array([1. if moving else 0.]),
                    'phase':np.array([float(native_phase)])},opt='only')
            duration=1000*(time.perf_counter()-tick);durations.append(duration);warm+=1
            section_marks.append(time.perf_counter())
            rows.append(dict(monotonic=now,mode=mode,elapsed=elapsed,tilt_deg=tilt,
                contacts=state['contact'].tolist(),q_native=leg['joint_positions'].tolist(),
                dq_native=leg['joint_velocities'].tolist(),R=est['body_rot_matrix'].tolist(),
                gyro_body=est['body_ang_rate'].tolist(),base_position=state['base_pos'].tolist(),
                base_velocity=state['base_vel'].tolist(),motor_request_Nm=motor.tolist(),
                requested_force_command=requested_drive.tolist(),
                sent_force_command=np.r_[motor,drive[10:]].tolist() if active else None,
                command_sent_monotonic_ns=sent_monotonic_ns,
                conditioned_proprio=np.r_[state['dof_pos'][6:16],state['dof_vel'][6:16],
                    state['base_quat'],state['base_ang'],state['base_vel'],state['contact']].tolist(),
                estimated_load_scale=controller.load.scale if getattr(controller,'load',None) is not None else 1.,
                phase=controller.phase,motion_start_s=controller.motion_start,
                feedback_source='recorded_simulation' if a.replay_check else 'live_robot',
                replay_time_s=replay_time,camera_ready_replay=replay_origin is not None,
                hardware_actuated=active, motor_bus_voltage_V=voltage,
                measured_motor_iq_A=[x[0][motor_snapshot['read_registers'].index('present_iq')]
                    if x is not None else None for x in motor_snapshot['values']],
                cpu_ms=duration))
            # Spread JSON encoding across ticks instead of serializing a
            # 50ms batch inside one control deadline.
            telemetry.write(json.dumps(rows.pop())+'\n')
            if now-last_publish>.05:
                atomic(a.folder/'wbc-state.json',dict(monotonic=now,mode=mode,updates=warm,
                    tilt_deg=tilt,contacts=state['contact'].tolist(),posture_error_rad=posture_error,
                    cpu_p95_ms=float(np.percentile(work_durations[-200:] or durations[-200:],95)),
                    compute_p95_ms=float(np.percentile(durations[-200:],95)),
                    active=active,elapsed=elapsed,stable_for_s=0 if stable_since is None else now-stable_since))
                last_publish=now
                telemetry.flush()
            if warm==100:(a.folder/'wbc-warm').touch()
            if mode!=previous_mode:print('WBC_MODE',mode,flush=True);previous_mode=mode
            work_durations.append(1000*(time.perf_counter()-tick))
            section_marks.append(time.perf_counter())
            section_samples.append(1000*np.diff(section_marks))
            deadline+=.005
            if deadline<time.monotonic()-.005:deadline=time.monotonic()
            remaining=deadline-time.monotonic()
            if remaining>0:time.sleep(remaining)
    except BaseException as exc:
        error=type(exc).__name__+': '+str(exc)
        atomic(a.folder/'wbc-fault.json',dict(reason=error,monotonic=time.monotonic()))
        raise
    finally:
        if a.allow_actuation:
            mm.LEG_COMMAND.set({'damping':np.ones(1)},opt='only')
            mm.THREAD_STATE.set({'low_level':np.array([2. if error else 0.])},opt='only')
        atomic(a.folder/'wbc-result.json',dict(error=error,updates=warm,
            cpu_ms=dict(zip(('median','p95','p99','max'),map(float,np.percentile(durations,[50,95,99,100])))) if durations else None,
            hardware_actuated=active_since is not None,crossing_requested=cross_start is not None,
            replay_complete=bool(a.replay_check and replay_time is not None and replay_time>=(len(recorded['state'])-1)*.005)))
        if work_durations:atomic(a.folder/'cycle-work-result.json',dict(
            milliseconds=dict(zip(('median','p95','p99','max'),map(float,np.percentile(work_durations,[50,95,99,100])))),
            includes='Live sensor reads, observer, controller, guards, memory publish and telemetry I/O',
            over_5ms=sum(t>5 for t in work_durations)))
        if section_samples:atomic(a.folder/'cycle-sections.json',dict(
            affinity=sorted(os.sched_getaffinity(0)),scheduler=os.sched_getscheduler(0),
            replay_started_after_camera_ready=replay_origin is not None,
            milliseconds={name:dict(zip(('median','p95','max'),map(float,np.percentile(np.asarray(section_samples)[:,i],[50,95,100]))))
                for i,name in enumerate(('shared_memory','freshness_and_observer','telemetry_read_and_gates','controller','operating_guards','logging'))}))
        for row in rows:telemetry.write(json.dumps(row)+'\n')
        telemetry.close()
        live_sensor_file.close()


if __name__=='__main__':main()
