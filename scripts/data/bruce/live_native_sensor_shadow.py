"""Bounded live sensor/compute audit. Motor writes and real robot MM are forbidden.

BEAR and PICO have separate readers. The estimator uses logical 2 ms ticks;
actual capture/arrival times and reuse are recorded separately, never relabelled
as fresh measurements. Hanging-leg odometry and discarded WBC goals are not a
qualification of standing, ground frame initialization or obstacle crossing.
"""
import os
for _name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[_name]='1'
import argparse,json,sys,time,threading,subprocess,traceback,multiprocessing,queue,hashlib
from pathlib import Path
import numpy as np


def percentiles(values):
    return dict(zip(('median','p95','p99','max'),np.percentile(values,[50,95,99,100]).tolist())) if len(values) else None


def wbc_shadow_worker(controller,plan,requests,out,core):
    """Receives private estimates; no ports are inherited/opened by this child."""
    if core is not None:os.sched_setaffinity(0,{core})
    rows=[];failure=None;previous_sequence=None;skipped=0
    try:
        while True:
            item=requests.get()
            if item is None:break
            sequence,state,estimate,leg_data,arrival=item
            if previous_sequence is not None:skipped+=max(0,sequence-previous_sequence-1)
            previous_sequence=sequence
            begin=time.monotonic()
            controller.mm.ESTIMATOR_STATE.set(estimate)
            controller.mm.LEG_STATE.set(leg_data)
            plan.update(com_position=estimate['com_position'].copy(),com_velocity=np.zeros(3))
            for side in ('right','left'):
                plan[side+'_foot_position']=estimate[side+'_ankle_position'].copy()
                plan[side+'_foot_velocity']=np.zeros(3)
                plan[side+'_foot_rot_matrix']=np.eye(3);plan[side+'_foot_ang_rate']=np.zeros(3)
            drive,_,status=controller.command(state,plan,estimated=estimate)
            end=time.monotonic()
            rows.append(dict(sequence=sequence,wbc_ms=1000*(end-begin),
                sample_to_output_ms=1000*(end-arrival),finite=bool(np.isfinite(drive).all()),
                qp_status=status['qp_status'],discarded_motor_output=drive.tolist()))
    except Exception:failure=traceback.format_exc()
    out.write_text(json.dumps(dict(rows=rows,failure=failure,skipped_estimates=skipped)))


def main(a):
    os.environ['BRUCE_STATIONARY_HIP_YAW_HOLD']='1'
    os.environ['BRUCE_STATIONARY_ATTITUDE_SCALE']='.5'
    os.environ['BRUCE_SUPPORTED_TRANSLATION_TRACKING']='1'
    sys.path.insert(0,str(a.repo))
    from Settings.BRUCE_macros import BEAR_port,BEAR_baudrate,PICO_port,PICO_baudrate
    from Library.ACTUATORS.BEAR_controller import TimedBEAR
    from Library.BRUCE_SENSE.Manager import SenseManager
    from bruce_hardware_frames import NATIVE_BEAR_TO_DH,MOTOR_TO_DH_OFFSET
    for port in (BEAR_port,PICO_port):
        if subprocess.run(['fuser',port],capture_output=True).returncode==0:
            raise RuntimeError('Port already owned; no readers started: '+port)
    def forbidden(*args,**kwargs):raise RuntimeError('Motor writes are forbidden in live shadow')
    for name in dir(TimedBEAR):
        if name.startswith(('set_','write_cfg','write_status')) or name in ('reboot','factory_reset','save_config'):
            setattr(TimedBEAR,name,forbidden)
    # Imports are completed before the bounded capture. Private controller never
    # imports the actual memory manager; its generator installs private arrays.
    controller=observer=None;child=None;requests=None;dropped=0
    if a.compute:
        from native_wbc_private import NativeWBCPrivate
        from native_rolling_sensor_estimator import NativeRollingSensorEstimator
        fixture=json.loads(a.fixture.read_text())
        controller=NativeWBCPrivate(a.repo,fixture,source_models=False)
        import Library.ROBOT_MODEL.BRUCE_kinematics as kin
        observer=NativeRollingSensorEstimator(a.repo,kin,geometry=a.geometry,
            velocity_lead=1.,moving_orientation_gain=.0001,compiled_filters=True)
        # Prime native math/QP with saved fixture, before opening serial ports.
        # Live run uses sensed angles and attitude; all generated goals discarded.
        plan={k:np.asarray(v) for k,v in fixture['PLANNER_COMMAND'].items()}
        plan.update(body_rot_matrix=np.eye(3),phase=np.array([0.]),mode=np.array([0.]))
        # Warm ALL exercised equations/QP before serial acquisition or enabling
        # any hardware. Preserve timings of cold startup separately in logs.
        for index in range(10):
            packet=dict(timestamp_s=index*.002,joint_positions=np.asarray(fixture['LEG_STATE']['joint_positions']),
                joint_velocities=np.zeros(10),imu_ang_rate=np.zeros(3),
                imu_acceleration=np.array([0.,0.,9.81]),foot_switches=np.ones(4))
            state=observer.update(packet)
            estimate=controller.set_state(state,leg_fk=observer.last_fk)
            controller.command(state,plan,estimated=estimate)
        observer=NativeRollingSensorEstimator(a.repo,kin,geometry=a.geometry,
            velocity_lead=1.,moving_orientation_gain=.0001,compiled_filters=True)
        if a.pipeline:
            context=multiprocessing.get_context('fork')
            if a.shared_estimate:
                from private_estimate_exchange import PrivateEstimateExchange
                requests=PrivateEstimateExchange(estimate)
            else:requests=context.Queue(maxsize=1)
            child=context.Process(target=wbc_shadow_worker,args=(controller,plan,requests,a.out.with_suffix('.wbc.json'),a.wbc_core))
            child.start()  # Fork before ports or reader threads exist.
        if a.estimator_core is not None:os.sched_setaffinity(0,{a.estimator_core})
    try:bear=TimedBEAR(port=BEAR_port,baudrate=BEAR_baudrate,timeout=.005,bulk_timeout=.010)
    except Exception:
        if child is not None:child.terminate();child.join()
        raise
    original_bulk=bear.bulk_comm
    def read_only_bulk(ids,read_registers,write_registers,write_data,error_mode=0):
        if len(write_registers) or len(write_data):forbidden()
        return original_bulk(ids,read_registers,[],[],error_mode)
    bear.bulk_comm=read_only_bulk
    ids=list(range(1,11))
    context=multiprocessing.get_context('fork')
    stop=context.Event() if a.reader_processes else threading.Event()
    lock=context.Lock() if a.reader_processes else threading.Lock()
    shared=context.RawArray('d',36) if a.reader_processes else None
    if shared is not None:shared[0]=-1.;shared[23]=-1.
    latest={};motor_rows=[];imu_rows=[];ticks=[];compute_rows=[];errors=[];threads=[];sm=None
    before=after=None;started=None;failure=None
    def motor_reader():
        if a.reader_processes:sm.close_port()
        if a.pipeline:os.sched_setaffinity(0,{6})
        deadline=time.monotonic();previous_time=None;filtered=np.zeros(10)
        try:
            while not stop.is_set():
                begin=time.monotonic()
                data=bear.bulk_read(ids,['present_position','present_velocity','present_iq','input_voltage'])
                end=time.monotonic()
                if len(data)!=10 or any(row is None or row[0] is None or len(row[0])!=4 for row in data):
                    errors.append('incomplete_motor_read');continue
                values=np.array([row[0] for row in data],dtype=float)
                if not np.isfinite(values).all():raise ValueError('Nonfinite motor telemetry')
                dt=.002 if previous_time is None else end-previous_time
                alpha=1-.9**(dt/.001)
                filtered+=(values[:,1]-filtered)*alpha;previous_time=end
                row=dict(sequence=len(motor_rows),begin=begin,arrival=end,values=values.tolist())
                motor_rows.append(row)
                with lock:
                    if shared is None:latest['motor']=(row['sequence'],begin,end,values[:,0].copy(),filtered.copy())
                    else:shared[:23]=np.r_[row['sequence'],begin,end,values[:,0],filtered]
                deadline+=.002;remaining=deadline-time.monotonic()
                if remaining>0:stop.wait(remaining)
                elif remaining<-.010:deadline=time.monotonic()
        except Exception:errors.append(traceback.format_exc());stop.set()
        finally:
            if a.reader_processes:
                a.out.with_suffix('.motor.json').write_text(json.dumps(dict(rows=motor_rows,errors=errors)))
                bear.ser.close()
    def imu_reader():
        if a.reader_processes:bear.ser.close()
        if a.pipeline:os.sched_setaffinity(0,{7})
        try:
            while not stop.is_set():
                begin=time.monotonic()
                if sm.read_data():
                    end=time.monotonic();row=dict(sequence=len(imu_rows),begin=begin,arrival=end,
                        acceleration=sm.accel.copy().tolist(),gyro=sm.omega.copy().tolist(),switches=sm.foot_contact.copy().tolist())
                    imu_rows.append(row)
                    with lock:
                        if shared is None:latest['imu']=(row['sequence'],begin,end,sm.accel.copy(),sm.omega.copy(),sm.foot_contact.copy())
                        else:shared[23:]=np.r_[row['sequence'],begin,end,sm.accel,sm.omega,sm.foot_contact]
                else:stop.wait(.0001)
        except Exception:errors.append(traceback.format_exc());stop.set()
        finally:
            if a.reader_processes:
                a.out.with_suffix('.imu.json').write_text(json.dumps(dict(rows=imu_rows,errors=errors)))
                sm.close_port()
    try:
        before=bear.get_torque_enable(*ids)
        if len(before)!=10 or not all(row is not None and row[0] is not None and float(row[0])==0 for row in before):
            raise RuntimeError('All ten motors must already be disabled')
        sm=SenseManager(port=PICO_port,baudrate=PICO_baudrate)
        sm.send_data(pico_mode='nominal')  # PICO stream only, never motor registers
        worker=context.Process if a.reader_processes else threading.Thread
        threads=[worker(target=motor_reader),worker(target=imu_reader)]
        for thread in threads:thread.start()
        start_deadline=time.monotonic()+2.
        while time.monotonic()<start_deadline and not stop.is_set():
            with lock:ready=('motor' in latest and 'imu' in latest) if shared is None else shared[0]>=0 and shared[23]>=0
            if ready:break
            stop.wait(.002)
        if not ready:raise RuntimeError('No complete encoder + IMU stream within two seconds')
        started=time.monotonic();deadline=started;index=0;previous_sequences=None
        while time.monotonic()-started<a.seconds and not stop.is_set():
            now=time.monotonic()
            with lock:
                if shared is None:motor=latest['motor'];imu=latest['imu']
                else:
                    array=np.array(shared[:]);motor=(int(array[0]),array[1],array[2],array[3:13],array[13:23])
                    imu=(int(array[23]),array[24],array[25],array[26:29],array[29:32],array[32:36])
            sequences=(motor[0],imu[0]);packet=dict(timestamp_s=index*.002,
                joint_positions=NATIVE_BEAR_TO_DH@motor[3]+MOTOR_TO_DH_OFFSET,
                joint_velocities=NATIVE_BEAR_TO_DH@motor[4],imu_acceleration=imu[3],
                imu_ang_rate=imu[4],foot_switches=imu[5])
            tick=dict(logical_timestamp_s=index*.002,actual_monotonic_s=now,
                motor_sequence=motor[0],imu_sequence=imu[0],motor_arrival_age_ms=1000*(now-motor[2]),
                imu_arrival_age_ms=1000*(now-imu[2]),motor_query_start_age_ms=1000*(now-motor[1]),
                repeated_motor=previous_sequences is not None and sequences[0]==previous_sequences[0],
                repeated_imu=previous_sequences is not None and sequences[1]==previous_sequences[1],
                scheduling_lateness_ms=1000*(now-deadline),packet=np.r_[packet['timestamp_s'],packet['joint_positions'],packet['joint_velocities'],imu[4],imu[3],imu[5]].tolist())
            if a.compute:
                t0=time.monotonic();state=observer.update(packet,moving=False);t1=time.monotonic()
                estimate=controller.set_state(state,leg_fk=observer.last_fk);t2=time.monotonic()
                # Suspended, unpowered posture is not a grounded standing pose.
                # Retarget to current measured COM/feet to exercise math only.
                plan.update(com_position=estimate['com_position'].copy(),com_velocity=np.zeros(3))
                for side in ('right','left'):
                    plan[side+'_foot_position']=estimate[side+'_ankle_position'].copy()
                    plan[side+'_foot_velocity']=np.zeros(3)
                    plan[side+'_foot_rot_matrix']=np.eye(3);plan[side+'_foot_ang_rate']=np.zeros(3)
                if requests is not None:
                    try:requests.put_nowait((index,state,estimate,controller.mm.LEG_STATE.get(),min(motor[1],imu[1])))
                    except queue.Full:dropped+=1
                    t3=time.monotonic();drive=np.array([]);status=dict(qp_status='pipelined')
                else:
                    drive,_,status=controller.command(state,plan,estimated=estimate);t3=time.monotonic()
                compute_rows.append(dict(estimator_ms=1000*(t1-t0),sensor_model_ms=1000*(t2-t0),
                    wbc_ms=1000*(t3-t2),total_ms=1000*(t3-t0),finite=bool(np.isfinite(drive).all()),
                    qp_status=status['qp_status'],discarded_motor_output=drive.tolist()))
            ticks.append(tick);previous_sequences=sequences;index+=1;deadline+=.002
            remaining=deadline-time.monotonic()
            if remaining>0:stop.wait(remaining)
        if errors:failure='Reader failures: '+repr(errors)
    except Exception:
        failure=traceback.format_exc()
    finally:
        stop.set()
        for thread in threads:thread.join(timeout=1.)
        if any(t.is_alive() for t in threads):failure='Reader did not stop within timeout'
        if a.reader_processes:
            for name in ('motor','imu'):
                path=a.out.with_suffix('.'+name+'.json')
                if path.exists():
                    capture=json.loads(path.read_text());errors.extend(capture['errors'])
                    if name=='motor':motor_rows=capture['rows']
                    else:imu_rows=capture['rows']
            if errors:failure='Reader failures: '+repr(errors)
        try:after=bear.get_torque_enable(*ids)
        finally:
            bear.ser.close()
            if sm is not None:
                try:sm.send_data(pico_mode='idle')
                finally:sm.close_port()
        if child is not None:
            requests.put(None,timeout=2.)
            child.join(timeout=3.)
            if child.is_alive():
                child.terminate();child.join();failure='Private WBC worker timed out'
    elapsed=0 if started is None else time.monotonic()-started
    source_files=[Path(__file__),Path(__file__).with_name('private_estimate_exchange.py'),
        Path(__file__).with_name('native_sensor_estimator.py'),Path(__file__).with_name('native_rolling_sensor_estimator.py'),
        Path(__file__).with_name('native_wbc_private.py'),a.repo/'Library/BRUCE_SENSE/Manager.py',
        a.repo/'Play/Walking/low_level.py',a.repo/'Startups/run_estimation.py']
    result=dict(scope='Live encoders/body IMU/binary contact shadow; no motor goals are written',
        hardware_actuated=False,motor_register_writes=False,real_robot_shared_memory=False,
        compute_enabled=a.compute,compute_topology='separate estimator/model and WBC processes; readers on cores 6/7' if a.pipeline else 'serial stages with independent sensor reader threads',
        independent_reader_processes=a.reader_processes,
        private_estimate_transport='latest coherent shared buffer' if a.shared_estimate else 'bounded pickle queue',
        dropped_estimates=dropped,
        arguments={key:str(value) if isinstance(value,Path) else value for key,value in vars(a).items()},
        source_sha256={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in source_files if path.exists()},
        torque_enable_before=before,torque_enable_after=after,failure=failure,reader_errors=errors,
        seconds=elapsed,motor_samples=len(motor_rows),imu_samples=len(imu_rows),control_ticks=len(ticks),
        motor_data=motor_rows,imu_data=imu_rows,control_data=ticks,compute_data=compute_rows,
        limitation='Arrival timestamps do not reveal sensor device latency. Reused/late inputs are logged; logical tick timestamps are not freshness. Suspended odometry and discarded motor output do not establish ground-frame, balance or crossing readiness.')
    if ticks:
        result['timing']={key:percentiles([row[key] for row in ticks]) for key in ('motor_arrival_age_ms','imu_arrival_age_ms','motor_query_start_age_ms','scheduling_lateness_ms')}
        result['repeated_inputs']={key:sum(row[key] for row in ticks) for key in ('repeated_motor','repeated_imu')}
        if len(ticks)>1:
            times=np.array([row['actual_monotonic_s'] for row in ticks])
            result['actual_tick_interval_ms']=percentiles(1000*np.diff(times))
            result['effective_tick_hz']=(len(times)-1)/(times[-1]-times[0])
    if compute_rows:
        rows=compute_rows[min(100,len(compute_rows)//2):]
        result['compute_timing']={key:percentiles([row[key] for row in rows]) for key in ('estimator_ms','sensor_model_ms','wbc_ms','total_ms')}
        result['all_discarded_outputs_finite']=all(row['finite'] for row in compute_rows)
        result['qp_status_counts']={str(k):int(v) for k,v in zip(*np.unique([row['qp_status'] for row in compute_rows],return_counts=True))}
    if child is not None and a.out.with_suffix('.wbc.json').exists():
        wbc=json.loads(a.out.with_suffix('.wbc.json').read_text())
        result['pipeline_wbc']=wbc
        if wbc['failure']:result['failure']=failure=wbc['failure']
        if wbc['rows']:
            result['pipeline_wbc_timing']={key:percentiles([row[key] for row in wbc['rows']]) for key in ('wbc_ms','sample_to_output_ms')}
            result['all_discarded_outputs_finite']=all(row['finite'] for row in wbc['rows'])
            result['qp_status_counts']={str(k):int(v) for k,v in zip(*np.unique([row['qp_status'] for row in wbc['rows']],return_counts=True))}
        result['wbc_received_estimates']=len(wbc['rows'])
        result['wbc_skipped_estimates']=wbc['skipped_estimates']
    result['all_motors_disabled_after']=bool(after is not None and len(after)==10 and all(
        row is not None and row[0] is not None and float(row[0])==0 for row in after))
    if not result['all_motors_disabled_after']:result['failure']=failure='Motor disabled state could not be confirmed after read-only shadow'
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print('LIVE_SHADOW_RESULT='+json.dumps({key:result[key] for key in result if key not in ('motor_data','imu_data','control_data','compute_data','pipeline_wbc')},ensure_ascii=False),flush=True)
    if failure:raise SystemExit(1)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('repo','out'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--seconds',type=float,default=3.);p.add_argument('--compute',action='store_true')
    p.add_argument('--fixture',type=Path);p.add_argument('--geometry',type=Path)
    p.add_argument('--pipeline',action='store_true');p.add_argument('--estimator-core',type=int);p.add_argument('--wbc-core',type=int,default=5)
    p.add_argument('--reader-processes',action='store_true')
    p.add_argument('--shared-estimate',action='store_true')
    args=p.parse_args()
    if not 0<args.seconds<=5:raise ValueError('Shadow duration bounded at five seconds')
    if args.compute and (args.fixture is None or args.geometry is None):p.error('--compute requires fixture and geometry')
    if args.pipeline and not args.compute:p.error('--pipeline requires --compute')
    if args.shared_estimate and not args.pipeline:p.error('--shared-estimate requires --pipeline')
    main(args)
