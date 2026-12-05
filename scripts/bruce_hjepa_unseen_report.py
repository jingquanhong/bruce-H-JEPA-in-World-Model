"""Summarize actual held-out physics outcomes, including unsuccessful runs."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import bruce_hjepa as b
from bruce_geometry_decoder import decode_latent_geometry


def report(root):
    summary=json.loads((root/'summary.json').read_text())
    checkpoint=Path(summary['manifest']['checkpoint'])
    model,cfg,artifact,device,_=b.load_checkpoint(checkpoint)
    del model
    forecasts=[];trajectory_hashes={};actuator_audits=[]
    for row in summary['results']:
        if 'run' not in row:continue
        run=Path(row['run']);decisions=(row.get('decisions') or {}).get('decisions',[])
        with np.load(run/'trace.npz') as trace:
            trajectory_hashes[row['id']]=hashlib.sha256(trace['motor_request'].tobytes()+trace['controller_proprio'].tobytes()).hexdigest()
            physical=trace['physics'];first=np.flatnonzero(physical[:,4]>.5)
            item=dict(id=row['id'],success=row['success'],outcome=row['outcome'],
                peak_motor_speed_rad_s=float(physical[:,1].max()),
                peak_requested_motor_velocity_rad_s=float(abs(trace['motor_request'][:,20:]).max()),
                contact_phase_at_end=int(trace['state'][-1,1]),final_hold_steps=int(physical[-1,6]))
            if len(first):
                i=int(first[0]);item.update(first_guard_clock_s=float(physical[i,0]),
                    speed_guard_component_triggered=bool(physical[i,1]>10.),
                    note='Speed component exceeds 10rad/s; other guard components not ruled out')
            actuator_audits.append(item)
        for number,event in enumerate(decisions,1):
            if event['selected_index'] is None:continue
            with np.load(run/f'hjepa_decision_{number}.npz') as f:
                valid=f['valid_candidate_indices'].tolist();local=valid.index(event['selected_index'])
                prediction=decode_latent_geometry(f['level1'][local],cfg,artifact)
                candidate=f['candidates'][event['selected_index']]
            with np.load(run/'trace.npz') as trace:
                start=int(round(event['clock_s']/.02));length=min(12,len(trace['foot_bounds'])-start)
                if length<=0:continue
                bounds=trace['foot_bounds'][start:start+length];q=trace['next_qpos'][start:start+length]
                quat=q[:,3:7];quat=quat/np.linalg.norm(quat,axis=1,keepdims=True)
                tilt=np.degrees(np.arccos(np.clip(1-2*(quat[:,1]**2+quat[:,2]**2),-1,1)))
                truth=np.c_[q[:,0],tilt,bounds[:,:,0,0],bounds[:,:,1,0],bounds[:,:,0,2]]
                error=prediction[:length]-truth
                tasks=np.c_[trace['state'][:,1],trace['tasks'][:,:12]]
                executed=tasks[start*10:(start+length)*10].reshape(length,130)
                command_rmse=np.sqrt(np.mean((executed-candidate[:length]).reshape(-1,13)**2,axis=0))
            forecasts.append(dict(id=row['id'],decision=number,clock_s=event['clock_s'],
                samples=length,rmse=dict(zip(b.PROBE_NAMES,np.sqrt(np.mean(error**2,axis=0)).tolist())),
                task_execution_rmse=dict(zip(['phase','com_x','com_y','com_z','com_vx','com_vy','com_vz',
                    'right_x','right_y','right_z','left_x','left_y','left_z'],command_rmse.tolist())),
                note='Nominal held-state proposals differ from live-feedback task execution',
                prediction=prediction[:length].tolist(),truth=truth.tolist()))
    outcome_counts={}
    for method in ('fixed','hjepa'):
        rows=[r for r in summary['results'] if r['method']==method and 'success' in r]
        outcome_counts[method]=dict(attempts=len(rows),successes=sum(r['success'] for r in rows),
            failures=sum(not r['success'] for r in rows))
    prefix_audits=[]
    for hjepa in [r for r in summary['results'] if r['method']=='hjepa' and r.get('decisions')]:
        fixed=next((r for r in summary['results'] if r['method']=='fixed' and
                    (r['height'],r['depth'],r['seed'])==(hjepa['height'],hjepa['depth'],hjepa['seed'])),None)
        if fixed is None or 'run' not in fixed:continue
        event=hjepa['decisions']['decisions'][0];end=int(round(event['clock_s']/.002))
        with np.load(Path(fixed['run'])/'trace.npz') as a,np.load(Path(hjepa['run'])/'trace.npz') as c:
            errors={key:float(np.max(abs(a[key][:end]-c[key][:end])))
                    for key in ('state','controller_proprio','motor_request')}
        prefix_audits.append(dict(height=hjepa['height'],depth=hjepa['depth'],seed=hjepa['seed'],
            prefix_s=event['clock_s'],max_absolute_differences=errors,identical=all(e==0 for e in errors.values())))
    count=sum(event['selected_index'] is not None for r in summary['results']
              for event in (r.get('decisions') or {}).get('decisions',[]))
    result=dict(summary,method_counts=outcome_counts,selected_action_forecasts=forecasts,
        world_model_selected_physics_trials=bool(count),model_selected_trial_count=count,
        paired_prefix_audits=prefix_audits,
        trajectory_uniqueness=dict(trial_records=len(trajectory_hashes),unique_trajectories=len(set(trajectory_hashes.values())),
            hashes=trajectory_hashes,note='Paired repeated trajectories are not independent data'),
        actuator_audits=actuator_audits,
        evidence_scope='Two supplied-dimension unseen geometry/seed conditions; no retraining',
        limitations=['Only one clearance choice before swing one, not full receding-horizon planning',
            'Obstacle dimensions supplied; unseen-obstacle perception not evaluated',
            'Nominal candidate futures hold current estimator state and assume nominal phase timing',
            'Actual task execution retains live feedback/contact gates and differs from nominal futures',
            'Motor fault/torque risk is not a learned planning target',
            'No population generalization or real robot success claim'])
    b.save_json(root/'report.json',result)
    plot(root,result)
    return result


def plot(root,result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    conditions=sorted({(r['height'],r['depth'],r['seed']) for r in result['results']})
    fig,axes=plt.subplots(len(conditions),2,figsize=(12,3.4*len(conditions)),squeeze=False)
    for i,(height,depth,seed) in enumerate(conditions):
        for row in result['results']:
            if (row['height'],row['depth'],row['seed'])!=(height,depth,seed) or 'run' not in row:continue
            with np.load(Path(row['run'])/'trace.npz') as trace:
                bounds=trace['foot_bounds'];t=.02*np.arange(1,len(bounds)+1)
            label=row['method']+': '+row['outcome'];color={'fixed':'tab:orange','hjepa':'tab:blue'}[row['method']]
            axes[i,0].plot(t,100*bounds[:,:,0,0].min(1),label=label,color=color)
            axes[i,1].plot(t,100*bounds[:,1,0,2],label=row['method'],color=color)
            for event in (row.get('decisions') or {}).get('decisions',[]):
                for ax in axes[i]:ax.axvline(event['clock_s'],color='gray',linestyle=':',lw=1)
        axes[i,0].axhline(100*(.08+depth+.005),color='black',linestyle='--',lw=1,label='full-foot goal')
        axes[i,1].axhline(100*height,color='black',linestyle='--',lw=1,label='bar height')
        axes[i,0].set(title=f'Unseen height {height*100:g}cm, depth {depth*100:g}cm; seed {seed}',ylabel='Trailing rear X (cm)')
        axes[i,1].set(title='Actual left foot height',ylabel='Left bottom Z (cm)')
        for ax in axes[i]:ax.set_xlabel('Simulation time (s)');ax.grid(alpha=.2);ax.legend(fontsize=7)
    fig.suptitle('Frozen H-JEPA parameter selection vs same fixed controller; actual physics outcomes',fontsize=11)
    fig.tight_layout();fig.savefig(root/'comparison.png',dpi=150);plt.close(fig)
    if result['selected_action_forecasts']:
        fig,axes=plt.subplots(len(result['selected_action_forecasts']),2,figsize=(11,3*len(result['selected_action_forecasts'])),squeeze=False)
        for i,row in enumerate(result['selected_action_forecasts']):
            pred=np.asarray(row['prediction']);truth=np.asarray(row['truth']);t=.02*np.arange(1,len(truth)+1)
            for ax,j,label in [(axes[i,0],3,'Left rear X (cm)'),(axes[i,1],7,'Left bottom Z (cm)')]:
                ax.plot(t,100*truth[:,j],label='Actual selected execution');ax.plot(t,100*pred[:,j],'--',label='Nominal forecast')
                ax.set(title=row['id'],xlabel='Future time (s)',ylabel=label);ax.grid(alpha=.2);ax.legend(fontsize=7)
        fig.tight_layout();fig.savefig(root/'online_forecast.png',dpi=150);plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=b.ROOT/'output/bruce_hjepa_unseen_20261204')
    report(p.parse_args().root)
