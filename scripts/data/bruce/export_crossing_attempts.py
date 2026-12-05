#!/usr/bin/env python3
"""Package complete RGB simulation attempts, including failures, for H-JEPA.

The prior successful-episode validator is used for every success. Failures must
pass data-integrity and no-root-actuation checks, but never success criteria.
"""
import argparse,hashlib,json
from pathlib import Path
import h5py
import numpy as np
from export_model_crossing_dataset import load_and_validate, action_spec


def export(runs,out):
    if out.exists():raise FileExistsError(out)
    rows=[];offset=0;temporary=out.with_suffix('.partial')
    configs=[json.loads((run/'config.json').read_text()) for run in runs]
    specs=[action_spec(cfg) for cfg in configs]
    if len(set(specs))!=1:raise ValueError('Separate datasets required for different action schemas')
    action_dim,action_schema=specs[0]
    fields=dict(pixels='pixels',action='action',proprio='proprio',qpos='qpos',qvel='qvel',
        next_qpos='next_qpos',next_qvel='next_qvel',foot_bounds='foot_bounds',contact='contact',
        applied_motor_torque='motor_torque_substeps',motor_speed='motor_velocity_substeps',
        screen_success='success',phase='waypoint_phase',
        sensor_proprio_substeps='sensor_proprio_substeps',
        controller_observed_state_substeps='controller_observed_state_substeps',
        ground_truth_state_substeps='controller_state_substeps',root_control_force='root_control_force')
    with h5py.File(temporary,'w',track_order=True) as h:
        h.attrs.update(domain='Genesis simulation',hardware_qualified=False,control_dt_s=.02,torque_dt_s=.005,
            pixels_view='External static simulator camera; not calibrated to body-mounted Orbbec viewpoint',
            action_schema=action_schema,
            local_actuator_dt_s=.001 if configs[0].get('firmware_force',False) else .005,
            observation_action_alignment='RGB/proprio at start of 20ms frame; closed-loop commands sampled each5ms; next state after frame',
            ground_truth_policy='qpos/qvel/ground_truth_* are evaluation labels; do not use as deployed sensor input',
            proprio_schema='q10,dq10,quat_wxyz4,world_gyro3,world_base_velocity3,contacts2',
            proprio_source='Causal estimated and predicted controller feedback; sensor_proprio_substeps also contains controller-conditioned feedback, not raw packets',
            success_definition='both whole feet beyond obstacle, no collision/guard, upright stable hold >=1sec')
        for run in runs:
            cfg=json.loads((run/'config.json').read_text());result=json.loads((run/'result.json').read_text())
            if result['strict_success']:cfg,result,data,checks=load_and_validate(run)
            else:
                blocks=[]
                for p in sorted((run/'traces').glob('*.h5')):
                    with h5py.File(p) as b:blocks.append({k:b[k][:,0] for k in b})
                data={k:np.concatenate([b[k] for b in blocks]) for k in blocks[0]};n=len(data['action'])
                checks=dict(rgb=data['pixels'].shape==(n,224,224,3),
                    actions=data['action'].shape==(n,action_dim),proprio=data['proprio'].shape==(n,32),
                    finite=all(np.isfinite(data[k]).all() for k in ['qpos','qvel','action','proprio']),
                    full_start=bool(data['full_start'].all()),
                    no_root_force=float(abs(data['root_control_force']).max())<1e-7,
                    continuity=bool(np.allclose(data['next_qpos'][:-1],data['qpos'][1:],atol=1e-6)))
                if not all(checks.values()):raise ValueError(f'{run}: {checks}')
            n=len(data['action'])
            for dest,source in fields.items():
                value=data[source]
                if dest not in h:h.create_dataset(dest,shape=(0,)+value.shape[1:],maxshape=(None,)+value.shape[1:],dtype=value.dtype,chunks=(1,)+value.shape[1:],compression='gzip',compression_opts=2)
                h[dest].resize(offset+n,axis=0);h[dest][offset:offset+n]=value
            for key,value in [('timestamp_s',np.arange(n,dtype=np.float32)*.02),('episode_success',np.full(n,result['strict_success'],dtype=bool)),('obstacle',np.tile([.5,cfg['thickness'],cfg['height'],cfg['center'],cfg['friction']],(n,1)).astype(np.float32))]:
                if key not in h:h.create_dataset(key,shape=(0,)+value.shape[1:],maxshape=(None,)+value.shape[1:],dtype=value.dtype)
                h[key].resize(offset+n,axis=0);h[key][offset:offset+n]=value
            rows.append(dict(run=str(run.resolve()),length=n,offset=offset,success=result['strict_success'],reason=result['reason'],seed=cfg['seed'],checks=checks,config=cfg))
            offset+=n
        h.create_dataset('ep_len',data=[r['length'] for r in rows]);h.create_dataset('ep_offset',data=[r['offset'] for r in rows]);h.create_dataset('ep_success',data=[r['success'] for r in rows])
        h.attrs['episode_sources']=json.dumps(rows,ensure_ascii=False)
    temporary.replace(out)
    report=dict(dataset=str(out.resolve()),episodes=len(rows),successes=sum(r['success'] for r in rows),failures=sum(not r['success'] for r in rows),transitions=offset,hardware_qualified=False,hjepa_keys_to_load=['pixels','action','proprio'],action_dim=action_dim,proprio_dim=32,sha256=hashlib.sha256(out.read_bytes()).hexdigest(),source_episodes=rows)
    out.with_suffix('.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!='source_episodes'},ensure_ascii=False))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--runs',nargs='+',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();export(a.runs,a.out)
