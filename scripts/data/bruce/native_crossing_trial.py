"""Isolated native supervisor: grounded balance -> one crossing -> landing hold.

Check opens no devices. Passive discards WBC commands and holds enable zero.
Start initializes on the rig. Balance/ground --feet-loaded enables balance
only. Cross --feet-loaded separately requests one step. Support-stop requires
the rig to carry the full weight. Contact switches cannot measure load.
"""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[name]='1'
import argparse,hashlib,json,signal,subprocess,sys,time,types,traceback,shutil
from pathlib import Path
import numpy as np
from native_crossing_runtime import atomic,observed_leg

HERE=Path(__file__).resolve().parent
SDK=Path('/home/khadas/BRUCE/BRUCE-OP')


def check():
    manifest=json.loads((HERE/'runtime_manifest.json').read_text())
    for name,digest in manifest.items():
        if hashlib.sha256((HERE/name).read_bytes()).hexdigest()!=digest:raise RuntimeError('Changed runtime file: '+name)
    cfg=json.loads((HERE/'config.json').read_text())
    if (cfg['height'],cfg['depth'],cfg['near'])!=(.04,.05,.08):raise RuntimeError('Unexpected obstacle configuration')
    initial=np.asarray(json.loads((HERE/'initialization.json').read_text())['native_joint_positions'])
    if initial.shape!=(10,) or not np.isfinite(initial).all():raise RuntimeError('Invalid initialization pose')
    if SDK.exists():
        for name,digest in json.loads((HERE/'native_expected_hashes.json').read_text()).items():
            if hashlib.sha256((SDK/name).read_bytes()).hexdigest()!=digest:raise RuntimeError('Native robot source changed: '+name)
    print('BUNDLE_FILES_CHECKED_NO_DEVICES_OPENED',flush=True)


def current():
    state=json.loads((HERE/'current-session.json').read_text());pid=state['pid']
    if b'native_crossing_trial.py' not in Path('/proc',str(pid),'cmdline').read_bytes():raise RuntimeError('No active crossing supervisor')
    folder=Path(state['folder'])
    if (folder/'finished').exists():raise RuntimeError('Session has finished')
    return folder,state


def physical_off(folder):
    from Library.ACTUATORS.BEAR_controller import BEARController
    from Settings.BRUCE_macros import BEAR_port,BEAR_baudrate,BEAR_LIST
    if subprocess.run(['fuser',BEAR_port],capture_output=True).returncode==0:raise RuntimeError('Motor port remains owned; cannot verify OFF')
    device=BEARController(BEAR_port,BEAR_baudrate)
    try:
        for _ in range(3):device.pbm.set_torque_enable(*[(i,0) for i in BEAR_LIST]);time.sleep(.04)
        registers=device.pbm.get_torque_enable(*BEAR_LIST)
        result=dict(registers=registers,all_off=all(row is not None and row[0]==0 and row[1]==128 for row in registers))
        atomic(HERE/'physical-off.json',result)
        if folder.exists():atomic(folder/'physical-off.json',result)
        if not result['all_off']:raise RuntimeError('Physical motor OFF verification failed')
    finally:device.pbm.close()


def supervise(passive=False):
    check()
    if not passive:
        gate=json.loads((HERE/'protected_trial_gate.json').read_text())
        if gate.get('allow_protected_trial') is not True:raise RuntimeError('Protected trial not yet qualified: '+gate['reason'])
        if gate.get('runtime_manifest_sha256')!=hashlib.sha256((HERE/'runtime_manifest.json').read_bytes()).hexdigest():
            raise RuntimeError('Protected-trial gate does not match this runtime')
    sys.path.insert(0,str(SDK));os.chdir(SDK)
    os.environ.update(BRUCE_CROSSING_BUNDLE=str(HERE),BRUCE_STATIONARY_HIP_YAW_HOLD='1',
        BRUCE_STATIONARY_ATTITUDE_SCALE='.5',BRUCE_SUPPORTED_TRANSLATION_TRACKING='1',
        BRUCE_CROSSING_SHADOW='1' if passive else '0')
    os.environ['PYTHONPATH']=str(HERE)+':'+str(SDK)+':'+os.environ.get('PYTHONPATH','')
    from Util.stationary_imu_heading_speed_test import Probe
    from Settings.BRUCE_macros import BEAR_port,PICO_port
    args=types.SimpleNamespace(hold_hip_yaw=True,keep_standing=True,manual_landing=True)
    probe=Probe(args);os.environ['BRUCE_CROSSING_SESSION']=str(probe.folder)
    os.environ['BRUCE_STATIONARY_TUNING_FILE']=str(probe.folder/'planner-tuning.json')
    os.environ['BRUCE_SUPPORTED_TRANSLATION_TUNING_FILE']=str(probe.folder/'translation-tuning.json')
    atomic(probe.folder/'planner-tuning.json',dict(forward_bias_m=.01,minimum_width_m=.04,lateral_bias_m=0.))
    atomic(probe.folder/'translation-tuning.json',dict(forward_weight=3.))
    segment=None
    def publish():
        atomic(HERE/'current-session.json',dict(pid=os.getpid(),folder=str(probe.folder),phase=probe.phase,monotonic=time.monotonic(),passive=passive))
    def watch():
        for name in ('planner-fault.json','sensor-fault.json','motor-command-fault.json'):
            path=probe.folder/name
            if path.exists():raise RuntimeError(name+': '+json.loads(path.read_text())['reason'])
        probe.watch();publish()
    def interrupted(*_):raise KeyboardInterrupt('Supervisor interrupted')
    for sig in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP):signal.signal(sig,interrupted)
    try:
        for port in (BEAR_port,PICO_port):
            if subprocess.run(['fuser',port],capture_output=True).returncode==0:raise RuntimeError('Device is already in use: '+port)
        if probe.mm.LEG_COMMAND.get()['BEAR_enable'][0]!=0:raise RuntimeError('Existing motor-enable command')
        snapshot=probe.folder/'runtime-source';snapshot.mkdir()
        for name in list(json.loads((HERE/'runtime_manifest.json').read_text()))+['runtime_manifest.json','protected_trial_gate.json']:
            shutil.copy2(HERE/name,snapshot/name)
        probe.mm.THREAD_STATE.set({key:np.zeros(1) for key in probe.mm.THREAD_STATE.get()})
        probe.mm.LEG_COMMAND.set({'BEAR_enable':np.zeros(1),'damping':np.zeros(1)},opt='only')
        probe.mm.PLANNER_COMMAND.set({'phase':np.zeros(1),'mode':np.zeros(1)},opt='only')
        segment=observed_leg(probe.folder,create=True)
        (probe.folder/'passive_check').touch();(probe.folder/'heartbeat').touch();probe.save_children()
        atomic(probe.folder/'limits.json',dict(maximum_seconds=None))
        log=(probe.folder/'guard.log').open('w');probe.logs['guard']=log
        probe.guard=subprocess.Popen([sys.executable,'-u',str(SDK/'Util/stationary_imu_heading_speed_test.py'),'--worker','guard','--folder',str(probe.folder)],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        probe.phase='warming_before_enable';publish()
        modules=[('sense','Startups.run_sense'),('estimation','native_crossing_state_worker'),
            ('low_level','native_crossing_wbc_hook'),('high_level','native_crossing_plan_worker')]
        for key,module in modules:probe.preload(key,module,key in ('low_level','high_level'))
        limit=time.monotonic()+180
        while not all((probe.folder/('warm_'+key)).exists() for key,_ in modules):
            watch();time.sleep(.02)
            if time.monotonic()>limit:raise RuntimeError('Native warmup timed out')
        log=(probe.folder/'bear.log').open('w');probe.logs['bear']=log
        worker=subprocess.Popen([str(SDK/'Startups/rt_run.sh'),sys.executable,'-u',str(Path(__file__)),'motor-worker','--folder',str(probe.folder)],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        os.sched_setaffinity(worker.pid,{4});probe.children['bear']=worker;probe.save_children();probe.wait_ready('bear')
        for key in ('sense','estimation'):probe.spawn(key);probe.wait_ready(key)
        if passive:
            probe.phase='full_pipeline_shadow';probe.spawn('high_level');probe.wait_ready('high_level')
            probe.spawn('low_level');probe.wait_ready('low_level')
            end=time.monotonic()+3
            while time.monotonic()<end:
                if probe.mm.LEG_COMMAND.get()['BEAR_enable'][0]!=0:raise RuntimeError('Unexpected enable during shadow')
                watch();time.sleep(.01)
            probe.stop_reason='PASS_FULL_NATIVE_PIPELINE_OUTPUT_DISCARDED';return
        target=np.array(json.loads((HERE/'initialization.json').read_text())['native_joint_positions'])
        q0=probe.mm.LEG_STATE.get()['joint_positions'].copy();duration=max(3.,float(np.max(abs(target-q0)))*15.)
        probe.phase='initializing_saved_pose';publish();start=time.monotonic()
        while time.monotonic()-start<duration:
            u=min(1.,(time.monotonic()-start)/duration);q=q0+(target-q0)*(10*u**3-15*u**4+6*u**5)
            probe.mm.LEG_COMMAND.set(dict(BEAR_enable=np.ones(1),BEAR_mode=np.array([2.]),goal_positions=q,goal_velocities=np.zeros(10),goal_torques=np.zeros(10)),opt='only')
            probe.enabled=True;watch()
            if np.max(abs(probe.mm.LEG_STATE.get()['joint_positions']-q))>.25:raise RuntimeError('Initialization tracking error >.25 rad')
            time.sleep(.01)
        probe.phase='await_ground';publish();print('POSE_READY_WAITING_ONSITE_GROUND_CONFIRMATION',flush=True)
        ground_since=None
        while True:
            watch();sense=probe.mm.SENSE_STATE.get();now=time.monotonic()
            contact=np.asarray(sense['foot_contacts']).reshape(2,2).any(axis=1).all()
            est=probe.mm.ESTIMATOR_STATE.get()
            fused_tilt=float(np.degrees(np.arccos(np.clip(est['body_rot_matrix'][2,2],-1,1))))
            norm=np.linalg.norm(sense['imu_acceleration'])
            gravity_tilt=float(np.degrees(np.arccos(np.clip(sense['imu_acceleration'][2]/max(norm,.001),-1,1))))
            grounded=contact and fused_tilt<5. and gravity_tilt<8.
            ground_since=(now if ground_since is None else ground_since) if grounded else None
            if (probe.folder/'operator-ready').exists() and ground_since is not None and now-ground_since>=.5:break
            time.sleep(.01)
        (probe.folder/'reset-ground').touch();limit=time.monotonic()+3
        while not (probe.folder/'ground-reset.json').exists():
            watch();time.sleep(.01)
            if time.monotonic()>limit:raise RuntimeError('Stationary grounded-frame reset did not complete')
        probe.phase='entering_balance';publish()
        probe.spawn('high_level');probe.wait_ready('high_level')
        probe.spawn('low_level');probe.wait_ready('low_level')
        probe.phase='standing_before';publish()
        print('BALANCE_ONLY_WAITING_EXPLICIT_CROSS_FEET_LOADED',flush=True)
        while True:
            watch();state_path=probe.folder/'crossing-state.json'
            if state_path.exists():
                state=json.loads(state_path.read_text());probe.phase=state['stage']
                if state['stable_after']:probe.phase='holding_after_crossing';print_once=not (probe.folder/'action-completed').exists()
                else:print_once=False
                if print_once:
                    atomic(probe.folder/'action-completed',dict(monotonic=time.monotonic(),stable_after=True,physical_obstacle_crossing_verified=False))
                    print('CROSSING_SEQUENCE_COMPLETED_HOLDING_BALANCE_OPERATOR_SUPPORT_THEN_SUPPORT_STOP',flush=True)
            start_path=probe.folder/'cross-start.json'
            request_path=probe.folder/'cross-request.json'
            if request_path.exists() and not (probe.folder/'preview-ready.json').exists():
                if time.monotonic()-json.loads(request_path.read_text())['monotonic']>8:
                    raise RuntimeError('Requested crossing preparation did not complete within 8 seconds')
            if start_path.exists() and not (probe.folder/'action-completed').exists():
                if time.monotonic()-json.loads(start_path.read_text())['monotonic']>16:raise RuntimeError('Crossing did not settle within 16 seconds')
            time.sleep(.01)
    except BaseException as exc:
        probe.stop_reason=repr(exc);traceback.print_exc();raise
    finally:
        try:probe.close()
        finally:
            shutdown_error=None
            try:physical_off(probe.archive)
            except BaseException as exc:
                shutdown_error=repr(exc);traceback.print_exc()
            if segment is not None:
                import posix_ipc
                base='BRUCE_CROSSING_'+probe.folder.name+'_LEG'
                segment.mem_addr.close();segment.mem_lock.close()
                for function,suffix in ((posix_ipc.unlink_shared_memory,'_mem'),(posix_ipc.unlink_semaphore,'_lock')):
                    try:function(base+suffix)
                    except posix_ipc.ExistentialError:pass
            atomic(HERE/'last-result.json',dict(result=probe.stop_reason,archive=str(probe.archive),passive=passive,
                hardware_enabled=probe.enabled,physical_shutdown_error=shutdown_error,all_motors_off=shutdown_error is None))
            if shutdown_error is not None:raise RuntimeError('Motor OFF verification failed: '+shutdown_error)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('check','passive','start','supervise','ground','balance','cross','status','support-stop','motor-worker'))
    p.add_argument('--feet-loaded',action='store_true',help='Onsite confirmation: feet bear the body weight, support only arrests a fall')
    p.add_argument('--folder',type=Path);a=p.parse_args()
    if a.action=='check':return check()
    if a.action=='motor-worker':
        sys.path.insert(0,str(SDK))
        if os.environ.get('BRUCE_CROSSING_SHADOW')=='1':
            from pybear import Manager
            original=Manager.BEAR.set_torque_enable
            def off_only(self,*values):
                return original(self,*[(int(value[0]),0) for value in values])
            Manager.BEAR.set_torque_enable=off_only
        from supported_crossing_launch import motor_worker
        return motor_worker(a.folder)
    if a.action=='passive':return supervise(True)
    if a.action=='supervise':return supervise(False)
    if a.action=='start':
        check()
        try:current()
        except (OSError,ValueError,RuntimeError):pass
        else:raise RuntimeError('Crossing supervisor already active')
        log=(HERE/'launch.log').open('a')
        child=subprocess.Popen([sys.executable,'-u',str(Path(__file__)),'supervise'],cwd=SDK,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        print('CROSSING_SUPERVISOR_PID',child.pid);return
    try:folder,state=current()
    except (OSError,ValueError,RuntimeError):
        if a.action!='status':raise
        print(json.dumps(dict(active=False,last_result=json.loads((HERE/'last-result.json').read_text()),
            physical_off=json.loads((HERE/'physical-off.json').read_text())),ensure_ascii=False,indent=2));return
    if a.action in ('ground','balance'):
        from native_operator_protocol import request_ground
        request_ground(folder,state,a.feet_loaded);return
    if a.action=='cross':
        from native_operator_protocol import request_cross
        request_cross(folder,state,a.feet_loaded);return
    if a.action=='support-stop':(folder/'operator-stop').touch();return
    for name in ('crossing-state.json','sensor-state.json','motor-command-fault.json','planner-fault.json'):
        if (folder/name).exists():state[name]=json.loads((folder/name).read_text())
    print(json.dumps(state,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
