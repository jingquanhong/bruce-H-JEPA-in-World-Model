"""Replay stationary controller inputs, measure CPU and compare desktop/ARM.

No hardware access. This audits the WBC/motor command core, not the planner,
live estimator pipeline, transport latency or closed-loop robot behavior.
"""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
import argparse,inspect,json,time
from pathlib import Path
import numpy as np


def main(a):
    root=Path(__file__).resolve().parent
    os.environ['BRUCE_URDF']=str(root/'assets/urdf/bruce_no_arms.urdf')
    from model_based_crossing import WalkingWBC
    from bear_force_reference import BearForceReference
    from bruce_hardware_frames import (urdf_to_native,native_to_urdf,native_jacobian,NATIVE_DH_TO_BEAR)
    data=np.load(root/'inputs.npz');cfg=json.loads((root/'profile.json').read_text())
    params=inspect.signature(WalkingWBC).parameters
    controller=WalkingWBC(data['initial_row'],**{k:v for k,v in cfg.items() if k in params and k!='row'},native_frames=True)
    controller.persistent_qp=True
    matrix=NATIVE_DH_TO_BEAR@native_jacobian(data['initial_row'][6:16])
    controller.rotor_diagonal=.00182*np.square(matrix).sum(axis=0)
    drive=BearForceReference();durations=[];commands=[]
    for row,diagnostic in zip(data['state'],data['diagnostic']):
        native=urdf_to_native(row[7:17]);native_v=native_jacobian(row[7:17])@row[23:33]
        tick=time.perf_counter_ns()
        q=native_to_urdf(native);dq=np.linalg.solve(native_jacobian(q),native_v)
        state=dict(base_pos=row[:3],base_quat=row[3:7],base_vel=row[17:20],base_ang=row[20:23],
            dof_pos=np.r_[np.zeros(6),q],dof_vel=np.r_[np.zeros(6),dq],contact=diagnostic[10:12].astype(bool))
        reference=(0,diagnostic[7:10],np.zeros(3),np.zeros(3),diagnostic[18:24].reshape(2,3),
            np.zeros((2,3)),np.zeros((2,3)),[0,1])
        torque=controller.command(state,reference)
        commands.append(drive.command(state,reference,torque))
        durations.append((time.perf_counter_ns()-tick)*1e-6)
    commands=np.asarray(commands);np.save(root/(a.prefix+'_commands.npy'),commands)
    report=dict(hostname=os.uname().nodename,hardware_io=False,hardware_qualified=False,
        scope='Stationary saved-feedback WBC + native conversion + force command assembly only; zero reference velocity/acceleration after preparation',
        excludes='Online planning, live sensor reads/estimation, motor command writes, motor/robot behavior',
        samples=len(durations),cpu_ms_percentiles=dict(zip(['p50','p95','p99','max'],np.percentile(durations,[50,95,99,100]))),
        over_5ms=sum(t>5 for t in durations))
    if a.expected:
        expected=np.load(a.expected);error=np.max(np.abs(expected-commands),axis=0)
        report.update(max_torque_difference_Nm=float(error[:10].max()),
            max_position_difference_rad=float(error[10:20].max()),max_velocity_difference_rad_s=float(error[20:].max()))
    (root/(a.prefix+'_report.json')).write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prefix',required=True);p.add_argument('--expected',type=Path)
    main(p.parse_args())
