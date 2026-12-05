#!/usr/bin/env python3
"""Bounded RGB + native shared-memory recording; never sends robot commands.

Raw records retain their own clocks and freshness flags. They are not labeled
successful and are not silently resampled into H-JEPA training rows. Leg-state
torque is explicitly unverified: the original force-mode driver may not update
that field. Actual motor current needs the driver's exchange log.
"""
import os
for _name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_name] = '1'
import argparse
import json
from pathlib import Path
import signal
import sys
import threading
import subprocess
import time

import h5py
import numpy as np


FIELDS = {
    'leg': ('time_stamp', 'joint_positions', 'joint_velocities', 'joint_torques', 'temperature', 'voltage'),
    'command': ('time_stamp', 'goal_torques', 'goal_positions', 'goal_velocities', 'BEAR_mode', 'BEAR_enable', 'damping'),
    'sense': ('time_stamp', 'imu_acceleration', 'imu_ang_rate', 'foot_contacts'),
    'estimator': ('time_stamp', 'body_position', 'body_velocity', 'body_rot_matrix', 'body_ang_rate', 'com_position', 'com_velocity'),
}


def append(group, name, values):
    values = np.asarray(values)
    if name not in group:
        group.create_dataset(name, shape=(0,)+values.shape[1:], maxshape=(None,)+values.shape[1:],
                             dtype=values.dtype, chunks=(min(len(values), 64),)+values.shape[1:], compression='lzf')
    dataset = group[name]
    start = len(dataset)
    dataset.resize(start+len(values), axis=0)
    dataset[start:] = values


def main(a):
    if not 0 < a.seconds <= 120 or not 10 <= a.state_hz <= 1000:
        raise ValueError('Require bounded duration <=120 s and 10..1000 Hz state logging')
    a.out.mkdir(parents=True, exist_ok=False)
    free = __import__('shutil').disk_usage(a.out).free
    if free < 1024**3:
        raise RuntimeError('Recorder requires at least 1 GiB free space')
    memories = None
    if not a.camera_only:
        sys.path.append(str(a.repo.resolve()))
        import Startups.memory_manager as mm
        memories = dict(leg=mm.LEG_STATE, command=mm.LEG_COMMAND,
                        sense=mm.SENSE_STATE, estimator=mm.ESTIMATOR_STATE)
    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    camera_status = dict(captured=0, error=None)
    start = time.monotonic_ns()
    meta = dict(domain='hardware_recording', purpose=a.purpose, camera_only=a.camera_only,
                success=None, outcome='unreviewed', autonomous_success_verified=False,
                robot_commands_written=False, state_hz_requested=a.state_hz,
                start_monotonic_ns=start, start_realtime_ns=time.time_ns(),
                rgb='224x224 RGB, Orbbec USB RGB via V4L2; no exposure timestamp available',
                timestamp_scope='host read begin/end are bounds on retrieval, not bounds on exposure; device/USB buffering unknown',
                command_units='native DH coordinates, Nm/rad/rad_s; BEAR mode retained per sample',
                torque_warning='LEG_STATE joint_torques can be stale in original force mode; not verified measured torque',
                freshness='Unix source timestamps use wall age; relative estimator timestamp must advance twice and remain changing within50ms; blocks are not atomic',
                storage_schema='v3: state/samples compound rows; camera external link to companion camera.h5',
                hjepa_ready=False)
    (a.out/'metadata.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2)+'\n')
    camera_log = (a.out/'camera-process.log').open('x')
    camera_process = subprocess.Popen(['taskset','-c','1','chrt','-o','0',sys.executable,str(Path(__file__).with_name('onboard_rgb_recorder.py')),
        '--out',str(a.out.resolve()),'--device',a.device,'--seconds',str(a.seconds)],
        stdout=camera_log,stderr=subprocess.STDOUT)
    if hasattr(os,'sched_setaffinity'):os.sched_setaffinity(0,{3})
    # Native writers share POSIX semaphores with this reader. Keep the reader
    # off the desktop CPU and runnable while holding a short copy lock.
    subprocess.run(['sudo','-n','chrt','-f','--pid','10',str(os.getpid())],check=True)
    state_rows = []
    periods = []
    previous = None
    source_progress = {}
    error = None
    with h5py.File(a.out/'raw.h5', 'x') as file:
        file.attrs['metadata'] = json.dumps(meta)
        def flush():
            if state_rows:
                group = file.require_group('state')
                dtype = np.dtype([(key, np.asarray(value).dtype, np.asarray(value).shape)
                                  for key,value in state_rows[0].items()])
                batch = np.empty(len(state_rows), dtype=dtype)
                for name in batch.dtype.names:
                    batch[name] = [row[name] for row in state_rows]
                append(group, 'samples', batch)
                state_rows.clear()
            file.flush()
        deadline = time.monotonic()
        try:
            while not stop.is_set() and (time.monotonic_ns()-start)*1e-9 < a.seconds:
                now_ns = time.monotonic_ns()
                wall_ns = time.time_ns()
                if previous is not None:
                    periods.append((now_ns-previous)*1e-6)
                previous = now_ns
                if memories is not None:
                    row = dict(read_begin_monotonic_ns=np.int64(now_ns), realtime_ns=np.int64(wall_ns))
                    for key, memory in memories.items():
                        block = memory.get()
                        for field in FIELDS[key]:
                            row[key+'_'+field] = np.asarray(block[field]).copy()
                        source_stamp = float(block['time_stamp'][0])
                        is_unix = source_stamp > 1e9
                        last_stamp, last_change, changes = source_progress.get(key,(None,now_ns,0))
                        if source_stamp != last_stamp:
                            last_change = now_ns; changes += 1
                        source_progress[key] = (source_stamp,last_change,changes)
                        age = wall_ns*1e-9-source_stamp if is_unix else (now_ns-last_change)*1e-9
                        row[key+'_age_s'] = age
                        row[key+'_timestamp_is_unix'] = is_unix
                        row[key+'_fresh'] = bool(np.isfinite(age) and -.02 <= age <= .05 and (is_unix or changes>=2))
                    row['read_end_monotonic_ns'] = np.int64(time.monotonic_ns())
                    state_rows.append(row)
                if len(state_rows) >= 256:
                    flush()
                if (a.out/'stop-recording').exists():
                    break
                deadline += 1./a.state_hz
                remaining = deadline-time.monotonic()
                if remaining > 0: time.sleep(remaining)
                elif remaining < -.01: deadline = time.monotonic()
        except Exception as exc:
            error = repr(exc)
        finally:
            stop.set()
            (a.out/'stop-camera').touch()
            try:camera_process.wait(timeout=4.)
            except subprocess.TimeoutExpired:
                camera_process.kill();camera_process.wait()
            camera_log.close()
            camera_result = a.out/'camera-result.json'
            camera_status = json.loads(camera_result.read_text()) if camera_result.exists() else dict(captured=0,error='Camera process terminated without result')
            if (a.out/'camera.h5').exists():
                file['camera'] = h5py.ExternalLink('camera.h5','/camera')
            flush()
            meta.update(duration_s=(time.monotonic_ns()-start)*1e-9, camera=camera_status,
                state_samples=len(file['state/samples']) if 'state' in file else 0,
                rgb_samples=len(file['camera/pixels']) if 'camera' in file else 0, error=error,
                state_period_ms_percentiles=np.percentile(periods, [50,95,99,100]).tolist() if periods else [])
            file.attrs['metadata'] = json.dumps(meta)
    (a.out/'result.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(meta, ensure_ascii=False), flush=True)
    if error or camera_status['error']:
        raise SystemExit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--repo', type=Path, default=Path('/home/khadas/BRUCE/BRUCE-OP'))
    parser.add_argument('--seconds', type=float, default=30.)
    parser.add_argument('--state-hz', type=float, default=1000.)
    parser.add_argument('--device', default='/dev/video60')
    parser.add_argument('--camera-only', action='store_true')
    parser.add_argument('--purpose', default='unreviewed_crossing_attempt')
    main(parser.parse_args())
