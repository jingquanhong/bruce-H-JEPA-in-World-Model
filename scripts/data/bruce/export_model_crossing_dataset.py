#!/usr/bin/env python3
"""Export successful model-controlled physics episodes with aligned RGB/actions."""
import argparse
import hashlib
import json
from pathlib import Path
import h5py
import numpy as np


def action_spec(cfg):
    if cfg.get('firmware_force',False):
        return 120, ('120 native BEAR direct-force commands, time-major 4x30; each host command is '
                     'feedforward motor torque Nm[10], raw motor position rad[10], motor velocity rad/s[10]')
    return 40, '40 requested URDF joint torques [Nm], time-major 4x10; feedback recomputed each5ms'


def load_and_validate(run):
    cfg=json.loads((run/'config.json').read_text())
    result=json.loads((run/'result.json').read_text())
    if not result['strict_success'] or cfg.get('learning') is not False:
        raise ValueError(f'Not a successful model-controlled episode: {run}')
    blocks=[]
    for path in sorted((run/'traces').glob('*.h5')):
        with h5py.File(path) as h:blocks.append({k:h[k][:,0] for k in h})
    data={k:np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    n=len(data['action']);far=cfg['center']+cfg['thickness']/2
    hold_steps=int(round(cfg.get('hold_seconds',1.)/.02))
    checks={
        'complete_rgb':data['pixels'].shape==(n,224,224,3) and data['pixels'].dtype==np.uint8,
        'aligned_commands':data['action'].shape==(n,action_spec(cfg)[0]),
        'starts_before_obstacle':float(data['qpos'][0,0])<cfg['center']-cfg['thickness']/2,
        'full_episode':bool(data['full_start'].all()),
        'strict_terminal':bool(data['success'][-1]) and int(data['outcome'][-1])==1,
        'settled_required_duration':hold_steps>=50 and n>=hold_steps and np.array_equal(data['hold'][-hold_steps:],np.arange(1,hold_steps+1)),
        'no_obstacle_contact':not data['obstacle_contact'].any(),
        'no_root_force':np.abs(data['root_control_force']).max()<1e-7,
        'heel_clearance':bool((data['foot_bounds'][-1,:,0,0]>far+.005).all()),
        'base_clearance':bool(data['next_qpos'][-1,0]>far+.03),
        'corridor':bool((data['foot_bounds'][:,:,0,1]>=-.245).all() and
                        (data['foot_bounds'][:,:,1,1]<=.245).all()),
        'motor_envelope':bool((np.abs(data['motor_torque_substeps'])<=data['motor_envelope_substeps']+1e-4).all()),
        'no_actuator_fault':not data['actuator_operating_guard_fault'].any(),
        'motor_speed_guard':float(np.abs(data['motor_velocity_substeps']).max())<=10.,
        'state_continuity':bool(np.allclose(data['next_qpos'][:-1],data['qpos'][1:],atol=1e-6)),
        'finite':all(np.isfinite(data[k]).all() for k in ('qpos','qvel','action','proprio')),
    }
    checks={k:bool(v) for k,v in checks.items()}
    if not all(checks.values()):raise ValueError(f'{run}: {[k for k,v in checks.items() if not v]}')
    return cfg,result,data,checks


def export(runs,out):
    if out.exists():raise FileExistsError(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    temporary=out.with_suffix('.partial');rows=[];offsets=[];lengths=[];offset=0
    mapping=dict(pixels='pixels',action='action',proprio='proprio',qpos='qpos',qvel='qvel',
        next_qpos='next_qpos',next_qvel='next_qvel',foot_bounds='foot_bounds',contact='contact',
        applied_motor_torque='motor_torque_substeps',motor_speed='motor_velocity_substeps',
        screen_success='success',phase='waypoint_phase')
    common_fields=None
    for run in runs:
        first=next(iter(sorted((run/'traces').glob('*.h5'))))
        with h5py.File(first) as source:fields=set(source.keys())
        common_fields=fields if common_fields is None else common_fields&fields
    configs=[json.loads((run/'config.json').read_text()) for run in runs]
    specs=[action_spec(cfg) for cfg in configs]
    if len(set(specs))!=1:raise ValueError('Separate datasets required for different action schemas')
    action_dim,action_schema=specs[0]
    with h5py.File(temporary,'w') as h:
        h.attrs['controller']='See episode_sources for the actual controller of each episode; no reinforcement learning'
        h.attrs['domain']='Genesis simulation, armless BRUCE, free floating base'
        h.attrs['pixels_view']='External static simulator camera; not calibrated to body-mounted Orbbec viewpoint'
        h.attrs['control_dt_s']=.02;h.attrs['torque_dt_s']=.005
        h.attrs['observation_action_alignment']='pixels/proprio/qpos at t before action; next_qpos after four 5ms torque commands'
        h.attrs['action_schema']=action_schema
        h.attrs['local_actuator_dt_s']=.001 if configs[0].get('firmware_force',False) else .005
        h.attrs['proprio_schema']='joint_q[10], joint_dq[10], base_quat_wxyz[4], world_angular_velocity[3], world_base_velocity[3], foot_contacts_r_l[2]'
        h.attrs['hardware_qualified']=False
        h.attrs['ground_truth_policy']='qpos/qvel and ground_truth_* are simulation evaluation labels, not deployable sensor observations'
        for run in runs:
            cfg,result,data,checks=load_and_validate(run)
            n=len(data['action']);offsets.append(offset);lengths.append(n)
            for dest,source in mapping.items():
                value=data[source]
                if dest not in h:
                    h.create_dataset(dest,shape=(0,)+value.shape[1:],maxshape=(None,)+value.shape[1:],
                        dtype=value.dtype,chunks=(1,)+value.shape[1:],compression='gzip',compression_opts=2)
                h[dest].resize(offset+n,axis=0);h[dest][offset:offset+n]=value
            extra=dict(sensor_proprio_substeps='sensor_proprio_substeps',
                controller_observed_state_substeps='controller_observed_state_substeps',
                local_motor_encoder_substeps='local_motor_encoder_substeps',
                ground_truth_state_substeps='controller_state_substeps')
            for dest,source in extra.items():
                if source not in common_fields:continue
                value=data[source]
                if dest not in h:
                    h.create_dataset(dest,shape=(0,)+value.shape[1:],maxshape=(None,)+value.shape[1:],
                        dtype=value.dtype,chunks=(1,)+value.shape[1:],compression='gzip',compression_opts=2)
                h[dest].resize(offset+n,axis=0);h[dest][offset:offset+n]=value
            for name,value in [('timestamp_s',np.arange(n,dtype=np.float32)*.02),
                    ('obstacle',np.tile([.5,cfg['thickness'],cfg['height'],cfg['center'],cfg['friction']],(n,1)).astype(np.float32))]:
                if name not in h:h.create_dataset(name,shape=(0,)+value.shape[1:],maxshape=(None,)+value.shape[1:],dtype=value.dtype)
                h[name].resize(offset+n,axis=0);h[name][offset:offset+n]=value
            rows.append(dict(run=str(run),length=n,offset=offset,checks=checks,
                obstacle=dict(width=.5,thickness=cfg['thickness'],height=cfg['height'],center=cfg['center']),
                seed=cfg['seed'],randomized=cfg['randomize'],friction=cfg['friction'],
                controller=cfg.get('controller'),hardware_qualified=False,
                perturbations=json.loads((run/'perturbations.json').read_text()) if (run/'perturbations.json').exists() else None,
                state_estimator=json.loads((run/'state_estimator.json').read_text()) if (run/'state_estimator.json').exists() else None,
                available_substep_feedback=[k for k in ('sensor_proprio_substeps','controller_observed_state_substeps') if k in data],
                peak_motor_speed_rad_s=float(np.abs(data['motor_velocity_substeps']).max()),
                peak_motor_current_A=float(np.abs(data['motor_torque_substeps']).max()/.35),
                video=str(run/'execution.mp4')))
            offset+=n
        h.create_dataset('ep_len',data=np.array(lengths,dtype=np.int64))
        h.create_dataset('ep_offset',data=np.array(offsets,dtype=np.int64))
        h.attrs['episode_sources']=json.dumps(rows,ensure_ascii=False)
    temporary.replace(out)
    sha=hashlib.sha256(out.read_bytes()).hexdigest()
    manifest=dict(dataset=str(out),sha256=sha,episodes=len(rows),transitions=offset,
        success_only=True,domain='simulation',hardware_qualified=False,source_episodes=rows,
        hjepa_keys_to_load=['pixels','action','proprio'],action_dim=action_dim,proprio_dim=32,
        obstacle_schema='width_y, thickness_x, height_z, center_x, friction',
        suggested_level1=dict(frameskip=1,num_steps=8,window_size=1))
    out.with_suffix('.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(dict(dataset=str(out),episodes=len(rows),transitions=offset,sha256=sha)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',type=Path,nargs='+',required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();export(a.runs,a.out)
