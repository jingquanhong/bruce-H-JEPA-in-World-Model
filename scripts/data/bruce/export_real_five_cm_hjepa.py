#!/usr/bin/env python3
"""Causally align onboard RGB, conditioned feedback and published force goals.

No actuation. Unknown/success/failure/aborted labels remain explicit. A success
label requires operator review; command completion never proves crossing.
"""
import argparse,hashlib,json
from pathlib import Path
import h5py,numpy as np


def export(a):
    records=[json.loads(line) for line in (a.session/'wbc-telemetry.jsonl').read_text().splitlines() if line.strip()]
    live=[r for r in records if r.get('hardware_actuated') and r.get('feedback_source')=='live_robot']
    trial=[r for r in live if r['mode'] in ('preparing_crossing','crossing','landing_balance')]
    if not trial:raise ValueError('No live hardware crossing request: passive/replay data is not a crossing episode')
    label=a.outcome;review=json.loads(a.review.read_text()) if a.review else None
    if label=='success':
        required=('obstacle_present','whole_feet_cleared','no_collision','no_fall','no_load_bearing_external_support')
        if not review or not all(review.get(k) is True for k in required) or review.get('balanced_seconds',0)<3:
            raise ValueError('Success requires explicit operator review of full clearance, unassisted balance >=3s and no collision/fall')
    begin=trial[0]['monotonic'];end=trial[-1]['monotonic']
    # Each trial retains the preparation, crossing and final three-second hold.
    if label=='success':
        stable_since=None;balance_verified=False
        for r in trial:
            if r.get('motion_start_s') is not None and r['mode']=='landing_balance':
                steady=(all(r['contacts']) and r['tilt_deg']<8 and np.linalg.norm(r['base_velocity'])<.05)
                stable_since=(r['monotonic'] if stable_since is None else stable_since) if steady else None
                if stable_since is not None and r['monotonic']-stable_since>=3:
                    end=r['monotonic'];balance_verified=True;break
        if not balance_verified:
            raise ValueError('Success requires recorded stable double support for 3s after both swings')
    sample_times=np.arange(begin,end-.020,.020,dtype=np.float64)
    observation_times=np.array([r['monotonic'] for r in live])
    commands=[r for r in live if r.get('command_sent_monotonic_ns') is not None and r.get('sent_force_command') is not None]
    command_times=np.array([r['command_sent_monotonic_ns']*1e-9 for r in commands])
    if len(commands)<4:raise ValueError('Insufficient published command history')
    with h5py.File(a.recording/'raw.h5') as raw:
        rgb_times=raw['camera/read_end_monotonic_ns'][:]*1e-9
        if not len(rgb_times):raise ValueError('No RGB observations')
        obs_indices=np.searchsorted(observation_times,sample_times,side='right')-1
        rgb_indices=np.searchsorted(rgb_times,sample_times,side='right')-1
        action_times=sample_times[:,None]+np.arange(4)[None]*.005
        action_indices=np.searchsorted(command_times,action_times,side='right')-1
        valid=(obs_indices>=0)&(rgb_indices>=0)&(action_indices>=0).all(1)
        obs_safe=np.maximum(obs_indices,0);rgb_safe=np.maximum(rgb_indices,0);action_safe=np.maximum(action_indices,0)
        valid&=(sample_times-observation_times[obs_safe]<=.010)
        valid&=(sample_times-rgb_times[rgb_safe]<=.100)
        valid&=(action_times-command_times[action_safe]<=.015).all(1)
        # Split at missing/stale samples: no clip can bridge a clock/data gap.
        intervals=[];start=None
        for i,good in enumerate(np.r_[valid,False]):
            if good and start is None:start=i
            if not good and start is not None:
                if i-start>=8:intervals.append((start,i))
                start=None
        if not intervals:raise ValueError('No contiguous valid 8-frame clips after causal timestamp checks')
        if a.out.exists():raise FileExistsError(a.out)
        a.out.parent.mkdir(parents=True,exist_ok=True)
        total=sum(b-a0 for a0,b in intervals);offset=0;sources=[]
        with h5py.File(a.out,'x') as dst:
            dst.create_dataset('pixels',shape=(total,224,224,3),dtype='u1',chunks=(1,224,224,3),compression='lzf')
            dst.create_dataset('proprio',shape=(total,32),dtype='f4')
            dst.create_dataset('action',shape=(total,120),dtype='f4')
            dst.create_dataset('timestamp_monotonic_s',shape=(total,),dtype='f8')
            dst.create_dataset('rgb_age_s',shape=(total,),dtype='f4')
            for lo,hi in intervals:
                length=hi-lo
                for j,k in enumerate(range(lo,hi)):
                    dst['pixels'][offset+j]=raw['camera/pixels'][rgb_indices[k]]
                    dst['proprio'][offset+j]=live[obs_indices[k]]['conditioned_proprio']
                    dst['action'][offset+j]=np.asarray([commands[x]['sent_force_command'] for x in action_indices[k]]).reshape(120)
                dst['timestamp_monotonic_s'][offset:offset+length]=sample_times[lo:hi]
                dst['rgb_age_s'][offset:offset+length]=sample_times[lo:hi]-rgb_times[rgb_indices[lo:hi]]
                sources.append(dict(offset=offset,length=length,source_start_s=float(sample_times[lo]),outcome=label));offset+=length
            dst.create_dataset('ep_len',data=[r['length'] for r in sources]);dst.create_dataset('ep_offset',data=[r['offset'] for r in sources])
            dst.create_dataset('ep_success',data=np.full(len(sources),1 if label=='success' else 0 if label in ('failure','aborted') else -1,dtype=np.int8))
            meta=dict(domain='physical_BRUCE',outcome=label,review=review,success_label_source='operator_review' if label=='success' else 'explicit_outcome',
                simulation_or_replay_rows_excluded=True,controller_dt_s=.005,record_dt_s=.020,action_dim=120,proprio_dim=32,
                action_schema='4x[feedforward motor Nm10, raw motor position rad10, motor velocity rad_s10]',
                action_alignment='Zero-order hold of actual shared-memory publish commands at t+[0,5,10,15]ms; motor-driver transport delay not measured',
                proprio_schema='Conditioned q10,dq10,quat_wxyz4,world_gyro3,world_base_velocity3,contacts2; includes causal5ms prediction',
                rgb_alignment='Latest image received by observation time, repeats allowed at camera rate; exposure time/USB buffering unknown',
                invalid_frame_samples_excluded=int((~valid).sum()),segments=sources,
                hjepa_keys_to_load=['pixels','action','proprio'],motor_exchange_trace=str(a.session/'motor-exchanges.bin'))
            dst.attrs['metadata']=json.dumps(meta,ensure_ascii=False)
    meta.update(dataset=str(a.out.resolve()),frames=total,sha256=hashlib.sha256(a.out.read_bytes()).hexdigest())
    a.out.with_suffix('.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(dataset=str(a.out),frames=total,segments=len(sources),outcome=label)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--session',type=Path,required=True);p.add_argument('--recording',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--outcome',choices=['unknown','success','failure','aborted'],default='unknown');p.add_argument('--review',type=Path)
    p.add_argument('--motion-seconds',type=float,default=1.66,help='Transfer + first swing + middle + second swing, before final hold')
    export(p.parse_args())
