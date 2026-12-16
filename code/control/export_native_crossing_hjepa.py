"""Export aligned native-500Hz simulation episodes, preserving failure labels."""

from tools.project_paths import relocate as relocate_recorded_paths
import argparse,hashlib,json
from pathlib import Path
import cv2,h5py,numpy as np
from evaluation_labels import load_run_result


def file_digest(path):
    digest=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def export(runs,out,allowed_strategies=('cross',)):
    if not runs:raise ValueError('No episodes to export')
    if out.exists():raise FileExistsError(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    temporary=out.with_suffix('.partial');offset=0;sources=[];lengths=[]
    try:
        with h5py.File(temporary,'x') as dst:
            for run in runs:
                result=load_run_result(run)
                if result['outcome'] in ('software_error','interrupted'):
                    raise ValueError(f'Incomplete/software-failed execution is not a physical failure sample: {run}')
                strategy=result.get('strategy',dict(type='cross'))['type']
                if strategy not in allowed_strategies:
                    raise ValueError(f'Unexpected strategy {strategy}: {run}; export separately or explicitly allow mixed strategies')
                if strategy=='bypass' and result['success'] and not result.get('strategy',{}).get('qualified_bypass',False):
                    raise ValueError('Bypass success requires an independent horizontal-route audit')
                trace=np.load(run/'trace.npz')
                prefix_audit=result.get('evaluation_label_audit')
                if prefix_audit is not None:
                    n=prefix_audit['complete_20ms_blocks']
                    per_tick={'state','truth_robot_state','motor_request','tasks','qp_status','com_velocity_correction',
                        'controller_proprio','sensor_packets','estimation_error','work_ms','contact_force_diagnostics'}
                    # Preserve all raw files; aligned evaluation HDF5 uses only
                    # complete causal20ms blocks, without padding a failure.
                    with trace as source:trace={k:source[k][:n*10] if k in per_tick else source[k] for k in source.files}
                state=trace['state'];truth=trace['truth_robot_state'];physics=trace['physics']
                n=len(physics)
                if len(state)!=10*n or len(truth)!=10*n:raise ValueError('Incomplete 500Hz/50Hz alignment')
                np.testing.assert_allclose(state[:,0],np.arange(10*n)*.002,atol=1e-8)
                np.testing.assert_allclose(truth[:,0],state[:,0],atol=1e-8)
                success=bool(result['success'])
                checks=dict(full_feet_beyond_far_face=bool((physics[-1,7:9]>result['metrics']['required_foot_rear_x_m']).all()),
                    no_obstacle_contact=not bool(physics[:,5].any()),
                    no_root_control_force=bool(np.max(abs(physics[:,3]))<1e-7),
                    motor_speed_within_guard=bool(physics[:,1].max()<=10),
                    no_actuator_guard=not bool(physics[:,4].any()),
                    continuous_three_second_hold=bool(n>=150 and np.array_equal(physics[-150:,6],np.arange(1,151))))
                if not checks['no_root_control_force']:raise ValueError('Supported motion cannot enter this dataset')
                if success and not all(checks.values()):raise ValueError(f'False success label: {run}, {checks}')
                if 'controller_proprio' in trace:proprio=trace['controller_proprio'][::10]
                else:
                    args=result.get('arguments',{})
                    if args.get('sensor_noise',0):raise ValueError('No observed proprio for noisy episode; truth substitution forbidden')
                    s=truth[::10]
                    proprio=np.c_[s[:,14:34],s[:,4:8],s[:,11:14],s[:,8:11],s[:,34:36]]
                action=trace['motor_request'].reshape(n,300)
                qpos=np.c_[truth[::10,1:8],truth[::10,14:24]]
                values=dict(action=action.astype('f4'),proprio=proprio.astype('f4'),qpos=qpos.astype('f4'),
                    timestamp_s=np.arange(n,dtype='f8')*.02,
                    root_control_force=np.zeros((n,6),dtype='f4'),
                    phase=state[::10,1].astype('i1'),physical_diagnostics=physics.astype('f4'),
                    screen_success=np.r_[np.zeros(n-1,dtype=bool),success])
                if result.get('feedback',{}).get('state_source')=='native-rolling':
                    # state columns 3:6 are causal rolling-sole estimator output,
                    # not truth_robot_state base position. Export them separately.
                    values['controller_base_position']=state[::10,3:6].astype('f4')
                if 'tasks' in trace and trace['tasks'].shape==(10*n,21):
                    # Only desired tasks, never measured feet (columns 12+).
                    values['task_action']=np.c_[state[:,1],trace['tasks'][:,:12]].reshape(n,130).astype('f4')
                # The aggregate diagnostic stores max absolute root force, so
                # expanding to six zero components is justified only by zero.
                for key in ('applied_motor_torque','motor_envelope','foot_bounds','next_qpos'):
                    if key in trace:values[key]=trace[key].astype('f4')
                if 'sensor_packets' in trace and trace['sensor_packets'].shape==(10*n,31):
                    values['raw_sensor_packets']=trace['sensor_packets'].reshape(n,10,31).astype('f8')
                if 'contact_force_diagnostics' in trace and trace['contact_force_diagnostics'].shape==(10*n,18):
                    values['wbc_contact_force_diagnostics']=trace['contact_force_diagnostics'].reshape(n,10,18).astype('f8')
                if 'applied_motor_torque' in trace and 'motor_envelope' in trace:
                    if np.any(abs(trace['applied_motor_torque'])>trace['motor_envelope']+1e-5):
                        raise ValueError('Applied motor torque exceeds its physical envelope')
                for key,value in values.items():
                    if len(value)!=n or not np.isfinite(value).all():raise ValueError(f'Invalid {key}')
                    if key not in dst:
                        if offset:continue # Optional auxiliary columns must cover all episodes.
                        dst.create_dataset(key,shape=(0,)+value.shape[1:],maxshape=(None,)+value.shape[1:],dtype=value.dtype,
                            chunks=(1,)+value.shape[1:],compression='gzip',compression_opts=2)
                    dst[key].resize(offset+n,axis=0);dst[key][offset:offset+n]=value
                if 'pixels' not in dst:
                    dst.create_dataset('pixels',shape=(0,224,224,3),maxshape=(None,224,224,3),dtype='u1',
                        chunks=(1,224,224,3),compression='gzip',compression_opts=2)
                dst['pixels'].resize(offset+n,axis=0)
                raw_rgb=run/'causal_rgb.h5'
                if raw_rgb.exists():
                    with h5py.File(raw_rgb) as camera:
                        image=camera['pixels']
                        if image.shape[1:]!=(224,224,3) or camera.attrs['fps']!=50:raise ValueError('Unexpected raw camera format')
                        if len(image)!=n and not (prefix_audit is not None and len(image)==n+1):raise ValueError('Raw RGB/action alignment differs')
                        dst['pixels'][offset:offset+n]=image[:n]
                    rgb_source='causal_rgb.h5: actual pre-action image; lossless per-frame storage'
                else:
                    video=cv2.VideoCapture(str(run/'execution.mp4'))
                    if abs(video.get(cv2.CAP_PROP_FPS)-50)>1e-5:raise ValueError('Video must be 50Hz')
                    try:
                        for j in range(n):
                            good,frame=video.read()
                            if not good:raise ValueError('Missing video frames')
                            pixels=cv2.cvtColor(cv2.resize(frame,(224,224),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
                            dst['pixels'][offset+j]=pixels
                        if video.read()[0]:
                            if prefix_audit is None or video.read()[0]:raise ValueError('Extra video frames: alignment unknown')
                    finally:video.release()
                    rgb_source='Decoded MP4 archive; lossy temporal codec may produce small prefix differences'
                sources.append(dict(run=str(run.resolve()),offset=offset,length=n,success=success,
                    outcome=result['outcome'],checks=checks,arguments=result.get('arguments',{}),
                    obstacle=result.get('obstacle',{}),
                    physics_engine=result.get('physics_engine','genesis'),strategy=result.get('strategy',dict(type='cross')),
                    contact_assumptions=relocate_recorded_paths(json.loads((run/'obstacle_assets/contact_assumptions.json').read_text()))
                        if (run/'obstacle_assets/contact_assumptions.json').exists() else None,
                    feedback_pipeline=result.get('feedback',dict(state_source='truth',receives_base_truth=True)),
                    contact_force_audit=result.get('contact_force_audit'),
                    source_sha256=result.get('source_sha256',{}),RGB_source=rgb_source))
                if prefix_audit is not None:sources[-1]['guard_failure_label_audit']=prefix_audit
                lengths.append(n);offset+=n
            dst.create_dataset('ep_len',data=np.array(lengths,dtype='i8'))
            dst.create_dataset('ep_offset',data=np.array([s['offset'] for s in sources],dtype='i8'))
            dst.create_dataset('ep_success',data=np.array([s['success'] for s in sources],dtype=bool))
            geometries=[dict(width_y_m=s['obstacle'].get('width_y_m',.5),
                depth_x_m=s['obstacle'].get('depth_x_m',s['arguments']['depth']),
                height_z_m=s['obstacle'].get('height_z_m',s['arguments']['height']),
                family=s['obstacle'].get('family','box')) for s in sources]
            uniform=all(g==geometries[0] for g in geometries)
            engines=sorted({s['physics_engine'] for s in sources})
            dst.create_dataset('ep_strategy',data=np.array([0 if s['strategy']['type']=='cross' else 1 for s in sources],dtype='i1'))
            meta=dict(domain='Free-base armless BRUCE simulation; engines: '+','.join(engines),physics_engines=engines,hardware_qualified=False,
                obstacle=geometries[0] if uniform else dict(varies_by_episode=True),episode_obstacles=geometries,
                hjepa_keys_to_load=['pixels','action','proprio'],action_dim=300,proprio_dim=32,
                action_schema='Time-major 10x30 native commands at t+[0,2,...,18]ms: motor feedforward Nm10, position rad10, velocity rad/s10',
                proprio_schema='URDF joint q10,dq10,base quaternion wxyz4,world gyro3,world base velocity3,foot contacts2',
                controller_base_position_schema='Optional causal observed base position3 from trace.state; only native-rolling episodes; never substituted with simulator truth',
                task_action_dim=130,
                task_action_schema='Time-major 10x13 at 2ms: native phase1, desired COM position3, COM velocity3, right ankle position3, left ankle position3. World/reset frame. Passed to WBC, not motor angle replay.',
                alignment='RGB and controller proprio at t before the 20ms command block; video is external static simulator camera',
                sensor_limit='See per-episode feedback_pipeline: truth-state baselines and sensor-only estimator rollouts are distinguished; synthetic IMU/switch measurements remain uncalibrated on hardware',
                proprio_semantics='Actual input to controller: nominal/synthetic state or sensor-derived estimate depending on episode feedback_pipeline; physical truth is only in diagnostic qpos/next_qpos',
                raw_sensor_packet_schema='Optional 10x31 at 500Hz: timestamp1, native DH joint q10,dq10, body gyro3,specific acceleration3, toe/heel contact bits4; no world pose or velocity fields',
                wbc_contact_force_diagnostics_schema='Optional 10x18 at 500Hz: clock1, phase1, observable contact bits4, requested point forces4x3; optimization forces, not external forces applied to the robot',
                record_dt_s=.02,controller_dt_s=.002,success_only=False,episode_sources=sources)
            dst.attrs['metadata']=json.dumps(meta,ensure_ascii=False)
        temporary.replace(out)
    except BaseException:
        if temporary.exists():temporary.unlink()
        raise
    meta.update(dataset=str(out.resolve()),episodes=len(sources),frames=offset,
        success_episodes=sum(s['success'] for s in sources),failure_episodes=sum(not s['success'] for s in sources),
        sha256=file_digest(out))
    out.with_suffix('.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:meta[k] for k in ('dataset','episodes','frames','success_episodes','failure_episodes')}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--runs',type=Path,nargs='+',required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--allow-bypass',action='store_true',help='Explicitly include bypass alongside crossing; each episode keeps its strategy label')
    a=p.parse_args();export(a.runs,a.out,('cross','bypass') if a.allow_bypass else ('cross',))
