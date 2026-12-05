"""Offline compute replay in private arrays, including on Khadas. NO actuation.

No robot shared memory, sensor/motor workers, serial or network are opened.
This measures compute throughput only, not live I/O or scheduler deadlines.
"""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[name]='1'
import argparse,json,sys,time
from pathlib import Path
import numpy as np


def main(a):
    def audit(event,args):
        if event=='open' and isinstance(args[0],(str,bytes)):
            path=os.fsdecode(args[0])
            if path.startswith(('/dev/tty','/dev/serial','/dev/i2c','/dev/spi','/dev/gpio','/dev/shm')):
                raise RuntimeError('Hardware/shared-memory access forbidden by private benchmark: '+path)
        if event=='socket.connect':raise RuntimeError('Network access forbidden by private benchmark')
    sys.addaudithook(audit)
    os.environ['BRUCE_STATIONARY_HIP_YAW_HOLD']='1'
    os.environ['BRUCE_STATIONARY_ATTITUDE_SCALE']='.5'
    os.environ['BRUCE_SUPPORTED_TRANSLATION_TRACKING']='1'
    from native_wbc_private import NativeWBCPrivate
    from native_rolling_sensor_estimator import NativeRollingSensorEstimator
    fixture=json.loads(a.fixture.read_text())
    controller=NativeWBCPrivate(a.repo,fixture,source_models=not a.compiled_native)
    import Library.ROBOT_MODEL.BRUCE_kinematics as kin
    observer=NativeRollingSensorEstimator(a.repo,kin,geometry=a.geometry,
        velocity_lead=1.,moving_orientation_gain=.0001,compiled_filters=a.compiled_native)
    stream=np.load(a.stream);packets=stream['sensor_packets'];tasks=stream['tasks'];phases=stream['state'][:,1]
    base={k:np.asarray(v) for k,v in fixture['PLANNER_COMMAND'].items()}
    base['body_rot_matrix']=np.eye(3)
    timings=[];statuses=[];finite=True;started=time.monotonic()
    for i,raw in enumerate(packets):
        packet=dict(timestamp_s=raw[0],joint_positions=raw[1:11],joint_velocities=raw[11:21],
            imu_ang_rate=raw[21:24],imu_acceleration=raw[24:27],foot_switches=raw[27:31])
        tick=time.perf_counter()
        state=observer.update(packet,moving=raw[0]>=2.)
        estimator_done=time.perf_counter()
        controller.clock[0]=.6+controller.steps*.002
        estimate=controller.set_state(state,leg_fk=observer.last_fk)
        model_done=time.perf_counter()
        plan={k:v.copy() for k,v in base.items()}
        plan.update(phase=np.array([phases[i]]),mode=np.array([float(raw[0]>=2.)]),
            com_position=tasks[i,:3],com_velocity=tasks[i,3:6])
        for k,side in enumerate(('right','left')):
            plan[side+'_foot_position']=tasks[i,6+3*k:9+3*k]
            plan[side+'_foot_velocity']=np.zeros(3)
            plan[side+'_foot_rot_matrix']=np.eye(3);plan[side+'_foot_ang_rate']=np.zeros(3)
        drive,_,status=controller.command(state,plan,estimated=estimate)
        finished=time.perf_counter()
        timings.append([1000*(estimator_done-tick),1000*(finished-tick),
            1000*(model_done-tick),1000*(finished-model_done)])
        statuses.append(status['qp_status']);finite=finite and bool(np.isfinite(drive).all())
    timings=np.asarray(timings)
    steady=timings[200:] if len(timings)>200 else timings
    result=dict(scope='Recorded-sensor compute replay with frozen foot position/COM tasks in private arrays; neither physics simulation nor live control qualification',
        hardware_actuated=False,shared_memory_attached=False,serial_opened=False,live_io_timing_qualified=False,
        samples=len(timings),compiled_native_models=a.compiled_native,all_motor_outputs_finite=finite,
        estimator_ms=dict(zip(('median','p95','p99','max'),np.percentile(steady[:,0],[50,95,99,100]).tolist())),
        estimator_and_wbc_ms=dict(zip(('median','p95','p99','max'),np.percentile(steady[:,1],[50,95,99,100]).tolist())),
        sensor_estimator_and_native_model_ms=dict(zip(('median','p95','p99','max'),np.percentile(steady[:,2],[50,95,99,100]).tolist())),
        wbc_only_ms=dict(zip(('median','p95','p99','max'),np.percentile(steady[:,3],[50,95,99,100]).tolist())),
        compute_pipeline_explanation='Saved native architecture separates estimator/model and WBC processes. Per-stage budgets are relevant to throughput; their sum plus communication determines latency. This serial replay does not qualify actual parallel scheduling.',
        compute_cycles_over_2ms=int((steady[:,1]>2.).sum()),wall_s=time.monotonic()-started,
        qp_status_counts={str(k):int(v) for k,v in zip(*np.unique(statuses,return_counts=True))},
        exclusions=['Actual sensor/motor communication','OS periodic scheduling','Online footstep/COM replanning','Physical tracking and balance'],
        native_model_binary=str(kin.__file__))
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print('PRIVATE_BENCH_RESULT='+json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('repo','fixture','geometry','stream','out'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--compiled-native',action='store_true');main(p.parse_args())
