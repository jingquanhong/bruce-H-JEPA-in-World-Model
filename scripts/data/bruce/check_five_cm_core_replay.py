"""Replay full recorded feedback through the portable core; no hardware I/O."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
import argparse,json,time
from pathlib import Path
import numpy as np


def main(a):
    root=Path(__file__).resolve().parent;os.environ['BRUCE_URDF']=str(root/'assets/urdf/bruce_no_arms.urdf')
    from five_cm_crossing_core import FiveCmCrossingCore
    data=np.load(root/'recorded_feedback.npz');profile=json.loads((root/'profile.json').read_text())
    core=FiveCmCrossingCore(data['initial_row'],profile);clock=0.;durations=[];drives=[];refs=[]
    for row,contacts in zip(data['state'],data['contacts']):
        state=dict(base_pos=row[:3],base_quat=row[3:7],base_vel=row[17:20],base_ang=row[20:23],
            dof_pos=np.r_[np.zeros(6),row[7:17]],dof_vel=np.r_[np.zeros(6),row[23:33]],contact=contacts)
        start=time.perf_counter_ns();drives.append(core.command(state,clock));durations.append((time.perf_counter_ns()-start)*1e-6)
        r=core.reference;refs.append(np.r_[r[0],r[1],r[2],r[3],np.asarray(r[4]).reshape(-1),
            np.asarray(r[5]).reshape(-1),np.asarray(r[6]).reshape(-1),[k in r[7] for k in range(2)]])
        clock+=.005
    drives=np.asarray(drives);difference=np.max(np.abs(drives-data['requested_drive']),axis=0)
    reference_error=float(np.max(np.abs(np.asarray(refs)-data['reference'])))
    report=dict(hostname=os.uname().nodename,hardware_io=False,hardware_actuated=False,
        samples=len(drives),simulation_source=profile['out'],motion_start_s=core.motion_start,
        max_torque_error_Nm=float(difference[:10].max()),max_position_error_rad=float(difference[10:20].max()),
        max_velocity_error_rad_s=float(difference[20:].max()),max_reference_error=reference_error,
        cpu_ms=dict(zip(['p50','p95','p99','max'],np.percentile(durations,[50,95,99,100]))),
        missed_5ms=sum(t>5 for t in durations),scope='Full core planning/preparation/WBC/force request on saved conditioned feedback; no live I/O or estimator',
        accepted_delay_queue_excluded=True,hardware_qualified=False)
    report['parity_pass']=bool(difference[:10].max()<.001 and difference[10:20].max()<.0001 and difference[20:].max()<.005 and reference_error<.001)
    (root/(a.name+'_core_replay.json')).write_text(json.dumps(report,indent=2)+'\n');np.save(root/(a.name+'_core_drive.npy'),drives)
    print(json.dumps(report))
    if not report['parity_pass']:raise SystemExit(1)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--name',required=True);main(p.parse_args())
