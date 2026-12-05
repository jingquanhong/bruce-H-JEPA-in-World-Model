"""Package the exact CPU controller used in a successful simulated rollout.

This operation only writes local files. The resulting bundle starts with motor
actuation disabled; live passive timing qualification is recorded separately.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import h5py
import numpy as np


def build(run, cpu_source, out):
    result=json.loads((run/'result.json').read_text())
    if not result['strict_success']:raise ValueError('Require a strict successful rollout')
    metadata=json.loads((run/'controller_rpc_metadata.json').read_text())
    for name,expected in metadata['source_sha256'].items():
        if hashlib.sha256((cpu_source/name).read_bytes()).hexdigest()!=expected:
            raise ValueError('CPU source differs from executed controller: '+name)
    out.mkdir(parents=True,exist_ok=False)
    for source in cpu_source.glob('*.py'):shutil.copy2(source,out/source.name)
    shutil.copytree(cpu_source/'assets',out/'assets')
    shutil.copy2(cpu_source/'sole_vertices.npz',out/'sole_vertices.npz')
    current=Path(__file__).resolve().parent
    for name in ('five_cm_cli.py','five_cm_supported_launch.py','five_cm_onboard_worker.py',
                 'motor_exchange_recorder.py','motor_operating_guard.py',
                 'onboard_crossing_recorder.py','onboard_rgb_recorder.py',
                 'export_real_five_cm_hjepa.py','check_five_cm_core_replay.py','align_native_standing_pose.py'):
        shutil.copy2(current/name,out/name)
    profile=json.loads((run/'config.json').read_text())
    # Preserve the float32 physics rotor values that were supplied to the CPU.
    profile['controller_rotor_diagonal']=json.loads((cpu_source/'profile.json').read_text())['controller_rotor_diagonal']
    blocks=[]
    for file in sorted((run/'traces').glob('*.h5')):
        with h5py.File(file) as h:
            blocks.append({k:h[k][:,0] for k in ('controller_observed_state_substeps',
                'sensor_proprio_substeps','controller_reference_substeps',
                'controller_requested_drive_substeps','controller_state_substeps')})
    data={k:np.concatenate([b[k] for b in blocks]).reshape((-1,blocks[0][k].shape[-1])) for k in blocks[0]}
    initial=np.zeros(22);truth=data['controller_state_substeps'][0]
    initial[:3]=truth[:3];initial[6:16]=truth[7:17]
    np.savez_compressed(out/'recorded_feedback.npz',initial_row=initial,
        state=data['controller_observed_state_substeps'],
        contacts=data['sensor_proprio_substeps'][:,-2:],
        reference=data['controller_reference_substeps'],
        requested_drive=data['controller_requested_drive_substeps'])
    (out/'profile.json').write_text(json.dumps(profile,ensure_ascii=False,indent=2)+'\n')
    (out/'deployment_gate.json').write_text(json.dumps(dict(allow_hardware_start=False,
        reason='Pending full live passive pipeline timing check; no hardware crossing performed',
        hardware_qualified=False,supervised_trial_only=True),indent=2)+'\n')
    (out/'provenance.json').write_text(json.dumps(dict(source_run=str(run.resolve()),
        cpu_controller=metadata,strict_simulation_success=True,
        robot_weight_measured=False,hardware_crossing_completed=False),ensure_ascii=False,indent=2)+'\n')
    hashes={str(p.relative_to(out)):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in out.rglob('*') if p.is_file() and '__pycache__' not in p.parts
        and p.name!='deployment_gate.json'}
    (out/'manifest.json').write_text(json.dumps(hashes,indent=2)+'\n')
    print(out.resolve())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('run','cpu-source','out'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();build(a.run,a.cpu_source,a.out)
