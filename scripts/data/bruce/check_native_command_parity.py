"""Replay swing derivative math on ARM; no robot memory or devices."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[key]='1'
import argparse,json,sys,time
from pathlib import Path
import numpy as np


def main(a):
    def audit(event,args):
        if event=='open' and isinstance(args[0],(str,bytes)) and os.fsdecode(args[0]).startswith(('/dev/tty','/dev/serial','/dev/shm','/dev/i2c','/dev/gpio')):
            raise RuntimeError('Hardware/shared-memory access forbidden')
        if event=='socket.connect':raise RuntimeError('Network access forbidden')
    sys.addaudithook(audit);sys.path.insert(0,str(a.repo));sys.path.insert(0,str(a.bundle))
    import Library.ROBOT_MODEL.BRUCE_kinematics as kin
    from native_swing_velocity import correct_native_swing_command
    data=np.load(a.inputs);result=[];durations=[]
    for i in range(len(data['phase'])):
        side=1 if data['phase'][i]==1 else 0;label=('right','left')[side]
        command=dict(goal_positions=data['q'][i],goal_velocities=data['dq'][i])
        estimate=dict(body_rot_matrix=data['R'][i],body_velocity=data['body_v'][i],body_ang_rate=data['gyro'][i])
        plan=dict(phase=np.array([data['phase'][i]]))
        plan.update({label+'_foot_velocity':data['foot_v'][i],label+'_foot_rot_matrix':np.eye(3),label+'_foot_ang_rate':np.zeros(3)})
        start=time.perf_counter();output=correct_native_swing_command(kin,command,estimate,plan);durations.append(1000*(time.perf_counter()-start))
        result.append(output['goal_velocities'])
    result=np.asarray(result);error=float(abs(result-data['expected']).max())
    report=dict(hardware_actuated=False,shared_memory_attached=False,serial_opened=False,
        samples=len(result),max_abs_velocity_error_rad_s=error,math_parity=error<1e-9,
        warm_compute_p95_ms=float(np.percentile(durations[10:],95)),warm_compute_max_ms=float(max(durations[10:])))
    a.out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
    if not report['math_parity']:raise RuntimeError('ARM swing command differs from source reference')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('repo','bundle','inputs','out'):p.add_argument('--'+name,type=Path,required=True)
    main(p.parse_args())
