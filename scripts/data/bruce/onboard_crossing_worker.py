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
    a=p.parse_args();root=Path(__file__).resolve().parent
    sys.path.append(str(a.repo))
    os.environ['BRUCE_URDF']=str(root/'assets/urdf/bruce_no_arms.urdf')
    import Startups.memory_manager as mm
    from conditioned_crossing_cpu import ConditionedCrossingCPU
    from crossing_hardware_feedback import HardwareFeedback
    from bruce_hardware_frames import (native_jacobian, NATIVE_DH_TO_BEAR,
        NATIVE_BEAR_TO_DH, MOTOR_TO_DH_OFFSET)
    from scipy.spatial.transform import Rotation
    profile=json.loads((root/'profile.json').read_text())
    row=np.load(root/'recorded_feedback.npz')['initial_row']
    controller=ConditionedCrossingCPU(row,profile)
    # Construct the active controller ahead of time, while motors are still
    # held by the supervisor in position mode. No QP planning at handover.
    activation_controller=ConditionedCrossingCPU(row,profile)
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
    durations=[];rows=[];last_publish=0.;overruns=0;burst=np.zeros(10)
    dose=np.zeros(10);error=None;stable_since=None
    motor_snapshot=None;last_motor_read=0.;initial_motor=None
    telemetry=(a.folder/'wbc-telemetry.jsonl').open('w')
    try:
        while not stop[0]:
            now=time.monotonic();dt=now-last if warm else .005;last=now
            if not a.allow_actuation and now-start>=a.seconds:break
            if (a.folder/'operator-stop').exists():break
            if a.allow_actuation and time.time()-(a.folder/'heartbeat').stat().st_mtime>1:
                raise RuntimeError('Local supervisor heartbeat stale')
            tick=time.perf_counter()
            leg=mm.LEG_STATE.get();est=mm.ESTIMATOR_STATE.get();sense=mm.SENSE_STATE.get()
            if now-last_motor_read>.02:
                motor_snapshot=json.loads((a.folder/'motor-latest.json').read_text())
                last_motor_read=now
            for data in (leg,sense):
                if time.time()-float(data['time_stamp'][0])>.05:
                    raise RuntimeError('Sensor feedback older than 50 ms')
            if not all(np.isfinite(x).all() for d in (leg,est,sense) for x in d.values()):
                raise RuntimeError('Nonfinite sensor feedback')
            state=feedback.update(leg,est,sense,max(.001,min(dt,.01)))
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
                if warm<100 or np.percentile(durations[-100:],95)>4.5:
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
            if active:
                if tilt>20:raise RuntimeError('Body tilt exceeds 20 degrees')
                if now-motor_snapshot['monotonic']>.1:
                    raise RuntimeError('Motor telemetry stale')
                if not 14.5<=float(leg['voltage'][0])<=16.8:raise RuntimeError('Measured battery voltage out of operating range')
                if float(leg['temperature'][0])>65:raise RuntimeError('Motor winding temperature above 65 C')
            request=a.folder/'cross-once'
            if active and request.exists() and cross_start is None:
                if now-active_since<3 or not stable or posture_error>.1:
                    atomic(a.folder/'request-rejected.json',{'reason':'Need 3 s stable balance and aligned starting pose'})
                    request.unlink()
                else:
                    cross_start=now;request.rename(a.folder/'cross-consumed')
                    dose[:]=0
            elapsed=0. if cross_start is None else now-cross_start
            if cross_start is not None:mode='crossing' if elapsed<controller.plan.ends[-1] else 'landing_balance'
            torque=controller.command(state,elapsed,hold=cross_start is None)
            native=np.linalg.solve(native_jacobian(state['dof_pos'][6:16]).T,np.clip(torque,-10.5,10.5))
            motor=NATIVE_BEAR_TO_DH.T@native
            motor*=min(1.,10.46/max(float(np.max(np.abs(motor))),1e-9))
            if active and now-active_since<.3:
                u=np.clip((now-active_since)/.3,0,1)
                blend=u**3*(10-15*u+6*u*u)
                motor=initial_motor*(1-blend)+motor*blend
            # Motor guards use current encoder feedback, not predicted angles.
            mq=NATIVE_DH_TO_BEAR@(leg['joint_positions']-MOTOR_TO_DH_OFFSET)
            mq=mq.copy();mq[[0,5]]-=np.pi/2
            mv=NATIVE_DH_TO_BEAR@leg['joint_velocities']
            limits=np.full(10,3.);limits[[0,5]]=np.pi/2
            v_index=motor_snapshot['read_registers'].index('input_voltage')
            voltage=min(x[0][v_index] for x in motor_snapshot['values'] if x is not None)
            if active and not 14.5<=voltage<=16.8:
                raise RuntimeError('Live motor-bus voltage out of range')
            speed0=27.3*max(voltage,12)*2*np.pi/60
            caps=np.where(motor*mv>0,10.46*np.maximum(0,1-np.abs(mv)/speed0),10.46)
            caps=np.minimum(caps,np.where(burst>=1.5,3.5,10.46))
            if active and active_since is not None and now-active_since>8 and (cross_start is None or elapsed>5):
                caps=np.minimum(caps,3.5)
            if active:
                if np.any(np.abs(mq)>limits-.02):raise RuntimeError('Motor angle operating guard')
                if np.any(np.abs(mv)>10):raise RuntimeError('Motor speed operating guard')
                if dt>.015:raise RuntimeError('Active control cycle missed 15 ms deadline')
                motor=np.clip(motor,-caps,caps)
                burst+=dt*(np.abs(motor)>3.5);dose+=dt*motor*motor
                # Match the trial energy guard for the crossing interval;
                # standing uses measured winding temperature plus 3.5 Nm cap.
                if cross_start is not None and elapsed<5 and np.any(dose>10.46**2*1.5):
                    raise RuntimeError('Trial motor I-squared-time operating guard')
                # No second writer exists during active mode. Supervisor
                # enabled position holding first; this worker never enables.
                mm.LEG_COMMAND.set({'BEAR_mode':np.zeros(1),
                    'goal_torques':NATIVE_DH_TO_BEAR.T@motor,
                    'time_stamp':np.array([time.time()])},opt='only')
            duration=1000*(time.perf_counter()-tick);durations.append(duration);warm+=1
            rows.append(dict(monotonic=now,mode=mode,elapsed=elapsed,tilt_deg=tilt,
                contacts=state['contact'].tolist(),q_native=leg['joint_positions'].tolist(),
                dq_native=leg['joint_velocities'].tolist(),R=est['body_rot_matrix'].tolist(),
                gyro_body=est['body_ang_rate'].tolist(),base_position=state['base_pos'].tolist(),
                base_velocity=state['base_vel'].tolist(),motor_request_Nm=motor.tolist(),
                hardware_actuated=active, motor_bus_voltage_V=voltage,
                measured_motor_iq_A=[x[0][motor_snapshot['read_registers'].index('present_iq')]
                    if x is not None else None for x in motor_snapshot['values']],
                cpu_ms=duration))
            if now-last_publish>.05:
                atomic(a.folder/'wbc-state.json',dict(monotonic=now,mode=mode,updates=warm,
                    tilt_deg=tilt,contacts=state['contact'].tolist(),posture_error_rad=posture_error,
                    cpu_p95_ms=float(np.percentile(durations[-200:],95)),
                    active=active,elapsed=elapsed,stable_for_s=0 if stable_since is None else now-stable_since))
                last_publish=now
                for record in rows:telemetry.write(json.dumps(record)+'\n')
                telemetry.flush();rows.clear()
            if warm==100:(a.folder/'wbc-warm').touch()
            if mode!=previous_mode:print('WBC_MODE',mode,flush=True);previous_mode=mode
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
            hardware_actuated=active_since is not None,crossing_requested=cross_start is not None))
        for row in rows:telemetry.write(json.dumps(row)+'\n')
        telemetry.close()


if __name__=='__main__':main()
