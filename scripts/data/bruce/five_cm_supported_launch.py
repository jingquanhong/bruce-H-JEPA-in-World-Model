"""Isolated BRUCE crossing supervisor. Default: no motor or device access.

Run using the original robot Python, not the CPU-controller virtualenv.
--run --passive-only checks the live pipeline without enabling motors.
--run initializes the supported robot, then requires an operator-grounded
marker and measured double contact before activating local balance.
"""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[name]='1'
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import signal
import subprocess
import sys
import time
import types
import numpy as np

REPO=Path('/home/khadas/BRUCE/BRUCE-OP')
ROOT=Path(__file__).resolve().parent


def motor_worker(folder):
    """Also publish feedback while motor enable is zero (bulk_read path)."""
    sys.path.insert(0,str(REPO));os.chdir(REPO)
    from pybear import Manager
    from motor_exchange_recorder import MotorExchangeRecorder, install
    exchange_recorder=MotorExchangeRecorder(folder)
    install(Manager.BEAR,exchange_recorder)
    from motor_operating_guard import install as install_guard
    import Startups.memory_manager as mm
    install_guard(Manager.BEAR,mm,folder)
    from Util.stationary_imu_heading_speed_test import motor_worker as original, atomic_json
    original_read=Manager.BEAR.bulk_read
    last=[0.]
    def read(self, ids, registers, *args, **kwargs):
        fields=list(registers)
        tracked='present_position' in fields and 'present_velocity' in fields
        if tracked:
            for field in ('present_iq','input_voltage'):
                if field not in fields:fields.append(field)
        result=original_read(self,ids,fields,*args,**kwargs)
        now=time.monotonic()
        if tracked and now-last[0]>.04:
            atomic_json(folder/'motor-latest.json',dict(monotonic=now,
                codes=[x[1] if x is not None else None for x in result] if result else None,
                read_registers=fields,values=result))
            last[0]=now
        return result
    Manager.BEAR.bulk_read=read
    try:original(folder)
    finally:exchange_recorder.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--passive-only',action='store_true')
    parser.add_argument('--motor-worker',action='store_true')
    parser.add_argument('--folder',type=Path)
    args=parser.parse_args()
    if args.motor_worker:
        if args.folder is None:parser.error('--motor-worker requires --folder')
        return motor_worker(args.folder)
    if not args.run:
        print('NO_MOTOR_ACCESS. Explicit --run required. Supported robot and onsite operator required.')
        return
    if not args.passive_only:
        gate=json.loads((ROOT/'deployment_gate.json').read_text())
        if not gate.get('allow_hardware_start',False):
            raise RuntimeError('Hardware start disabled: '+gate['reason'])
    for rel, expected in json.loads((ROOT/'manifest.json').read_text()).items():
        if hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()!=expected:
            raise RuntimeError('Deployment file hash mismatch: '+rel)
    sys.path.insert(0,str(REPO));os.chdir(REPO)
    ownership=(ROOT/'controller.lock').open('a')
    try:fcntl.flock(ownership,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise RuntimeError('Another supervisor owns this entry')
    from Settings.BRUCE_macros import BEAR_port,BEAR_baudrate,BEAR_LIST
    for port in {str(Path(BEAR_port).resolve()),'/dev/ttyUSB1','/dev/ttyACM0'}:
        if subprocess.run(['fuser',port],capture_output=True).returncode==0:
            raise RuntimeError('Serial port already in use; existing controller unchanged: '+port)
    import Startups.memory_manager as preflight_mm
    if preflight_mm.LEG_COMMAND.get()['BEAR_enable'][0]!=0:
        raise RuntimeError('Existing enable command; existing controller unchanged')
    from Library.ACTUATORS.BEAR_controller import BEARController
    before=BEARController(BEAR_port,BEAR_baudrate)
    try:initial_enable=before.pbm.get_torque_enable(*BEAR_LIST)
    finally:before.pbm.close()
    if not all(x is not None and x[0]==0 and x[1]==128 for x in initial_enable):
        raise RuntimeError('Require all ten physical motors OFF before taking ownership')
    from Util.stationary_imu_heading_speed_test import Probe, atomic_json
    from Play.Walking.walking_macros import PARAMETER_DEFAULT,FOOT_CLEARANCE
    settings=types.SimpleNamespace(keep_standing=True,hold_hip_yaw=False,
        manual_landing=True,foot_spacing=PARAMETER_DEFAULT[FOOT_CLEARANCE])
    probe=Probe(settings)
    atomic_json(probe.folder/'physical_before_start.json',dict(registers=initial_enable,all_off=True))
    recorder=None;recording=None
    atomic_json(ROOT/'current-session.json',dict(folder=str(probe.folder),
        supervisor_pid=os.getpid(),crossing_proven=False))
    def interrupted(*_):raise KeyboardInterrupt('Supervisor interrupted')
    for sig in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP):signal.signal(sig,interrupted)
    try:
        probe.mm.THREAD_STATE.set({k:np.zeros(1) for k in probe.mm.THREAD_STATE.get()})
        probe.mm.LEG_COMMAND.set({'BEAR_enable':np.zeros(1),'damping':np.zeros(1)},opt='only')
        probe.save_children();(probe.folder/'heartbeat').touch()
        # Same PICO stream as passive diagnosis; no foot-contact wait inside
        # the sensor process. Grounding is checked here with the operator.
        (probe.folder/'passive_check').touch()
        atomic_json(probe.folder/'limits.json',{'maximum_seconds':None})
        guardlog=(probe.folder/'guard.log').open('w');probe.logs['guard']=guardlog
        # Guard imports must not inherit FIFO priority on the supervisor CPU.
        probe.guard=subprocess.Popen(['taskset','-c','5','chrt','-o','0',sys.executable,'-u',
            str(REPO/'Util/stationary_imu_heading_speed_test.py'),
            '--worker','guard','--folder',str(probe.folder)],
            stdout=guardlog,stderr=subprocess.STDOUT,start_new_session=True)
        probe.phase='warming_native_sensors'
        for key,module in [('sense','Startups.run_sense'),('estimation','Startups.run_estimation')]:
            probe.preload(key,module)
        end=time.monotonic()+180
        while not all((probe.folder/('warm_'+key)).exists() for key in probe.children):
            probe.watch();time.sleep(.02)
            if time.monotonic()>end:raise RuntimeError('Sensor warmup timeout')
        bearlog=(probe.folder/'bear.log').open('w');probe.logs['bear']=bearlog
        bear=subprocess.Popen([str(REPO/'Startups/rt_run.sh'),sys.executable,'-u',
            str(Path(__file__)), '--motor-worker','--folder',str(probe.folder)],
            stdout=bearlog,stderr=subprocess.STDOUT,start_new_session=True)
        os.sched_setaffinity(bear.pid,{4});probe.children['bear']=bear
        probe.save_children();probe.wait_ready('bear')
        for key,module in [('sense','Startups.run_sense'),('estimation','Startups.run_estimation')]:
            probe.spawn(key,module);probe.wait_ready(key)
        time.sleep(.2)
        log=(probe.folder/'low_level.log').open('w');probe.logs['low_level']=log
        command=[str(ROOT.parent/'venv/bin/python'),'-u',str(ROOT/'five_cm_onboard_worker.py'),
                 '--repo',str(REPO),'--folder',str(probe.folder)]
        command+=['--seconds','30','--replay-check'] if args.passive_only else ['--allow-actuation']
        child=subprocess.Popen([str(REPO/'Startups/rt_run.sh'),*command],
            stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        os.sched_setaffinity(child.pid,{7})
        # A read-only worker does not publish the low_level thread flag.
        if not args.passive_only:
            probe.children['low_level']=child;probe.save_children()
        end=time.monotonic()+30
        while not (probe.folder/'wbc-warm').exists():
            probe.watch();time.sleep(.01)
            if child.poll() is not None:raise RuntimeError('CPU worker exited: '+(probe.folder/'low_level.log').read_text()[-2000:])
            if time.monotonic()>end:raise RuntimeError('CPU worker warmup timeout')
        # Raise priority only after preloads finish: native Probe pins children
        # after Popen, and FIFO inheritance can otherwise starve this parent
        # before it gets a chance to move a heavy Python import off CPU0.
        subprocess.run(['sudo','-n','chrt','-f','--pid','10',str(os.getpid())],check=True)
        (ROOT/'recordings').mkdir(exist_ok=True)
        recording_segments=[];recording_started=0.
        def start_recording():
            nonlocal recorder,recording,recording_started
            if recorder is not None and recorder.poll() is None:
                recorder.send_signal(signal.SIGINT)
                end=time.monotonic()+8
                while recorder.poll() is None:
                    probe.watch();time.sleep(.01)
                    if time.monotonic()>end:raise RuntimeError('Old recorder did not stop')
            suffix='' if not recording_segments else '-segment'+str(len(recording_segments)+1)
            recording=ROOT/'recordings'/(probe.folder.name+suffix)
            recording_segments.append(str(recording))
            link=probe.folder/'recording';link.unlink(missing_ok=True)
            link.symlink_to(recording,target_is_directory=True)
            atomic_json(probe.folder/'recording_path.json',{'path':str(recording),'segments':recording_segments})
            recorderlog=(ROOT/(recording.name+'-recorder.log')).open('w')
            recorder=subprocess.Popen(['taskset','-c','3','chrt','-o','0',str(ROOT.parent/'venv/bin/python'),str(ROOT/'onboard_crossing_recorder.py'),
                '--out',str(recording),'--seconds','120','--state-hz','500',
                '--purpose','passive_pipeline_replay_check' if args.passive_only else 'unreviewed_supervised_5cm_crossing_attempt'],
                stdout=recorderlog,stderr=subprocess.STDOUT,start_new_session=True)
            recorderlog.close();recording_started=time.monotonic();end=recording_started+20
            while not (recording/'camera-ready').exists():
                probe.watch();time.sleep(.02)
                if recorder.poll() is not None:raise RuntimeError('RGB recorder exited before ready')
                if time.monotonic()>end:raise RuntimeError('RGB recorder warmup timeout')
        start_recording()
        if args.passive_only:
            probe.phase='passive_full_pipeline'
            while child.poll() is None:
                if probe.mm.LEG_COMMAND.get()['BEAR_enable'][0]!=0:
                    raise RuntimeError('Unexpected enable in passive check')
                probe.watch();time.sleep(.01)
            if child.returncode:raise RuntimeError('Read-only pipeline failed')
            timing=json.loads((probe.folder/'cycle-work-result.json').read_text())
            worker_result=json.loads((probe.folder/'wbc-result.json').read_text())
            if timing['milliseconds']['p95']>4.5:
                raise RuntimeError('Full pipeline missed 200Hz timing gate: '+str(timing['milliseconds']))
            if not worker_result.get('replay_complete',False):
                raise RuntimeError('Camera-ready replay did not cover the full recorded crossing')
            probe.stop_reason='PASS_READ_ONLY_FULL_PIPELINE';return
        from sys import path
        path.insert(0,str(ROOT))
        from bruce_hardware_frames import urdf_to_native
        target=urdf_to_native(np.load(ROOT/'recorded_feedback.npz')['initial_row'][6:16])
        q0=probe.mm.LEG_STATE.get()['joint_positions'].copy()
        duration=max(5.,float(np.max(np.abs(target-q0)))*15)
        atomic_json(probe.folder/'initialization.json',dict(initial_native=q0.tolist(),
            target_native=target.tolist(),duration_s=duration,source='unchanged_native_initial_pose'))
        print('SUPPORTED_POSE_INITIALIZATION_START',duration,'seconds',flush=True)
        probe.phase='initializing_native_pose';start=time.monotonic()
        while time.monotonic()-start<duration:
            u=min(1.,(time.monotonic()-start)/duration)
            q=q0+(target-q0)*(u*u*u*(10-15*u+6*u*u))
            probe.mm.LEG_COMMAND.set({'BEAR_enable':np.ones(1),'BEAR_mode':np.array([2.]),
                'goal_positions':q,'goal_velocities':np.zeros(10),'goal_torques':np.zeros(10)},opt='only')
            probe.enabled=True;probe.watch()
            if np.max(np.abs(probe.mm.LEG_STATE.get()['joint_positions']-q))>.25:
                raise RuntimeError('Supported initialization tracking error >0.25 rad')
            time.sleep(.01)
        probe.mm.LEG_COMMAND.set({'goal_positions':target},opt='only')
        probe.phase='await_ground'
        print('POSE_READY_OPERATOR_LOWER_WITH_SUPPORT',probe.folder,flush=True)
        stable_since=None;trim_completed=False
        while True:
            probe.watch();now=time.monotonic()
            if now-recording_started>80:start_recording();stable_since=None
            if recorder.poll() is not None:raise RuntimeError('Recorder exited while waiting for grounding')
            if (probe.folder/'operator-ready').exists() and not trim_completed:
                trimlog=(probe.folder/'grounded-trim-process.log').open('w')
                trim=subprocess.Popen(['taskset','-c','5','chrt','-o','0',sys.executable,str(ROOT/'align_native_standing_pose.py'),
                    '--session',str(probe.folder),'--root',str(ROOT),'--apply'],stdout=trimlog,stderr=subprocess.STDOUT)
                try:
                    end=time.monotonic()+20
                    while trim.poll() is None:
                        probe.watch();time.sleep(.01)
                        if time.monotonic()>end:raise RuntimeError('Grounded trim deadline exceeded')
                    if trim.returncode:raise RuntimeError('Grounded trim failed; see grounded_trim.json')
                finally:
                    if trim.poll() is None:trim.terminate();trim.wait(timeout=2)
                    trimlog.close()
                trim_completed=True;stable_since=None
                if time.monotonic()-recording_started>40:start_recording()
                continue
            w=json.loads((probe.folder/'wbc-state.json').read_text())
            if now-w['monotonic']>.1:raise RuntimeError('CPU worker heartbeat stale')
            stable=(w['tilt_deg']<8 and all(w['contacts']) and
                    w['posture_error_rad']<.1 and w['cpu_p95_ms']<4.5)
            stable_since=(now if stable_since is None else stable_since) if stable else None
            if trim_completed and stable_since is not None and now-stable_since>5:break
            time.sleep(.01)
        # Only the worker writes motor commands after this point. Its own
        # activation gate independently rechecks pose, contacts and timing.
        (probe.folder/'activate').touch()
        probe.phase='local_balance'
        print('LOCAL_BALANCE_ACTIVATING',probe.folder,flush=True)
        while True:
            probe.watch();now=time.monotonic()
            w=json.loads((probe.folder/'wbc-state.json').read_text())
            if now-w['monotonic']>.1:raise RuntimeError('CPU worker heartbeat stale')
            probe.phase=w['mode']
            atomic_json(ROOT/'current-session.json',dict(folder=str(probe.folder),
                state=w,supervisor_pid=os.getpid(),crossing_proven=False))
            time.sleep(.01)
    except BaseException as error:
        probe.stop_reason=type(error).__name__+': '+str(error)
        print('SUPERVISOR_STOP',probe.stop_reason,flush=True)
        raise
    finally:
        (probe.folder/'recording').unlink(missing_ok=True)
        cleanup_errors=[]
        try:probe.close()
        except BaseException as cleanup_error:
            cleanup_errors.append('Probe close: '+repr(cleanup_error))
            # Recover the serial port even if archiving or normal shutdown
            # failed. Only terminate children belonging to this supervisor.
            for owned in probe.children.values():
                if owned.poll() is None:
                    try:
                        os.killpg(owned.pid,signal.SIGTERM);owned.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        os.killpg(owned.pid,signal.SIGKILL);owned.wait(timeout=2)
                    except ProcessLookupError:pass
        # Original driver exits into damping. For this supported diagnostic,
        # explicitly disable and verify all ten physical registers afterwards.
        from Library.ACTUATORS.BEAR_controller import BEARController
        from Settings.BRUCE_macros import BEAR_port,BEAR_baudrate,BEAR_LIST
        b=None;off=None
        try:
            b=BEARController(BEAR_port,BEAR_baudrate)
            for _ in range(5):
                b.pbm.set_torque_enable(*[(i,0) for i in BEAR_LIST]);time.sleep(.04)
            off=b.pbm.get_torque_enable(*BEAR_LIST)
            print('FINAL_OFF_REGISTERS',off,flush=True)
            atomic_json(probe.archive/'physical_off_check.json',dict(registers=off,
                all_off=all(x is not None and x[0]==0 and x[1]==128 for x in off)))
        except BaseException as cleanup_error:
            cleanup_errors.append('Physical OFF verification: '+repr(cleanup_error))
        finally:
            if b is not None:b.pbm.close()
        if recorder is not None:
            recorder.send_signal(signal.SIGINT) if recorder.poll() is None else None
            try:recorder.wait(timeout=8)
            except subprocess.TimeoutExpired:recorder.kill();recorder.wait()
        atomic_json(ROOT/'last-session.json',dict(archive=str(probe.archive),recording=str(recording),
            physical_off=off,cleanup_errors=cleanup_errors,autonomous_crossing_success_verified=False))
        if cleanup_errors:raise RuntimeError('; '.join(cleanup_errors))


if __name__=='__main__':main()
