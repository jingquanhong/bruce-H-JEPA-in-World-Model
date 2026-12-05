#!/usr/bin/env python3
"""Package a validated simulation controller for CPU integration/replay."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path
import xml.etree.ElementTree as ET
import h5py
import numpy as np


def main(run,out):
    if out.exists():raise FileExistsError(out)
    result=json.loads((run/'result.json').read_text())
    if not result['strict_success']:raise ValueError('Successful physics execution required')
    cfg=json.loads((run/'config.json').read_text())
    states=[];requests=[];contacts=[]
    for p in sorted((run/'traces').glob('*.h5')):
        with h5py.File(p) as h:
            states.append(h['controller_state_substeps'][:,0].reshape(-1,33))
            requests.append(h['joint_torque_request_substeps'][:,0].reshape(-1,10))
            if 'sensor_proprio_substeps' in h:
                contacts.append(h['sensor_proprio_substeps'][:,0,:,:][:,:,-2:].reshape(-1,2)>0.5)
    states=np.concatenate(states);requests=np.concatenate(requests)
    out.mkdir(parents=True)
    source=Path(__file__).parent
    for name in ('model_based_crossing.py','crossing_cpu_controller.py','bruce_expert.py',
                 'qualification.py','check_crossing_cpu_bundle.py','bruce_hardware_frames.py'):
        shutil.copy2(source/name,out/name)
    urdf=source.parents[2]/'BRUCE-OP-main/Simulation/models/bruce/urdf/bruce_no_arms.urdf'
    (out/'assets/urdf').mkdir(parents=True);(out/'assets/meshes').mkdir()
    shutil.copy2(urdf,out/'assets/urdf'/urdf.name)
    for mesh in ET.parse(urdf).getroot().findall('.//mesh'):
        p=(urdf.parent/mesh.get('filename')).resolve();shutil.copy2(p,out/'assets/meshes'/p.name)
    initial=np.zeros(22);initial[:3]=states[0,:3];initial[6:16]=states[0,7:17]
    # Match the executing controller's clock exactly at contact switches;
    # multiplying an integer by dt can round to the opposite side of a switch.
    times=[];elapsed=0.
    for _ in states:times.append(elapsed);elapsed+=.005
    np.savez(out/'recorded_inputs.npz',initial_row=initial,state=states,
             time_s=np.asarray(times),torque_requested=requests,
             contacts=np.concatenate(contacts) if contacts else np.empty((0,2),dtype=bool))
    (out/'profile.json').write_text(json.dumps(cfg,indent=2)+'\n')
    metadata=dict(status='simulation_validated_CPU_integration_candidate',hardware_qualified=False,
        hardware_io_implemented=False,source_successful_run=str(run),
        interface='CrossingCPUController.step(state, measured_battery_voltage, dt=.005)',
        cpu_dependencies=['numpy','scipy','osqp','pinocchio'],gpu_required=False,neural_model_required=False,
        hardware_coordinates='URDF to legacy DH uses nonlinear hip Euler conversion and virtual-work torque Jacobian; bruce_hardware_frames.py',
        check_command='python3 check_crossing_cpu_bundle.py',
        integration_target='existing BRUCE estimator and supervised motor driver; retain the validated IMU walking version',
        state_mapping=dict(base_pos='Bruce.p_wb',base_vel='Bruce.v_wb',
            base_quat='wxyz quaternion converted from Bruce.R_wb',base_ang='Bruce.R_wb @ Bruce.w_bb',
            joint_order=['hip_yaw_r','hip_pitch_r','hip_roll_r','knee_pitch_r','ankle_pitch_r',
                         'hip_yaw_l','hip_pitch_l','hip_roll_l','knee_pitch_l','ankle_pitch_l']),
        remaining=['No connection to Khadas was available',
            'Onboard CPU timing and exact firmware/state-frame adapter must be verified',
            'Physical crossing has not been executed or validated'],
        stock_hardware='original motors, original linkage, original battery per user confirmation')
    (out/'integration.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+'\n')
    hashes={str(p.relative_to(out)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in out.rglob('*') if p.is_file()}
    (out/'source_sha256.json').write_text(json.dumps(hashes,indent=2)+'\n')
    print(out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();main(a.run,a.out)
