#!/usr/bin/env python3
"""Check a CPU candidate by replaying recorded sensor inputs; never drives motors."""
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np


def main():
    root=Path(__file__).resolve().parent
    os.environ['BRUCE_URDF']=str(root/'assets/urdf/bruce_no_arms.urdf')
    manifest=json.loads((root/'source_sha256.json').read_text())
    for rel,sha in manifest.items():
        if hashlib.sha256((root/rel).read_bytes()).hexdigest()!=sha:
            raise RuntimeError('Source or model changed: '+rel)
    from crossing_cpu_controller import CrossingCPUController
    profile=json.loads((root/'profile.json').read_text())
    samples=np.load(root/'recorded_inputs.npz')
    controller=CrossingCPUController(samples['initial_row'],profile)
    times=[];errors=[]
    for index,(t,row,expected) in enumerate(zip(samples['time_s'],samples['state'],samples['torque_requested'])):
        dof=np.r_[row[:3],np.zeros(3),row[7:17]]
        dq=np.r_[row[17:20],row[20:23],row[23:33]]
        state=dict(base_pos=row[:3],base_quat=row[3:7],base_vel=row[17:20],base_ang=row[20:23],
                   dof_pos=dof,dof_vel=dq)
        if 'contacts' in samples and len(samples['contacts']):state['contact']=samples['contacts'][index]
        start=time.perf_counter();tau=controller.requested_torque(state,float(t));times.append(time.perf_counter()-start)
        errors.append(np.max(np.abs(tau-expected)))
    if max(errors)>1e-3:raise RuntimeError('CPU controller replay differs from recorded requests: '+str(max(errors)))
    result=dict(passed=True,recorded_200Hz_updates=len(times),maximum_torque_replay_error_Nm=float(max(errors)),
        controller_cpu_p95_ms=float(np.percentile(times,95)*1000),
        controller_cpu_max_ms=float(max(times)*1000),
        timing_scope='this machine only; not Khadas timing',hardware_io=False,hardware_qualified=False)
    (root/'offline_check.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':main()
