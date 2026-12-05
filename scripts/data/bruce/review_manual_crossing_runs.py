"""Summarize archived physical trials; no robot interfaces are imported."""
import argparse,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    records=[]
    for folder in sorted((a.root/'hardware').glob('step-*')):
        result=json.loads((folder/'result.json').read_text());row={'episode':folder.name,'reported_result':result['result']}
        for name in ('crossing-state','planner-fault','motor-command-fault','physical-off'):
            f=folder/(name+'.json')
            if f.exists():row[name]=json.loads(f.read_text())
        reason=row.get('planner-fault',{}).get('reason','')
        gate=row.get('planner-fault',{}).get('last_contact_gate')
        if 'gate timed out' in reason:
            row['category']='first_lift_gate';row['lateral_error_cm']=100*gate[4] if gate else None
        elif 'Stale sensor' in reason:row['category']='stale_sensor'
        elif 'tracking/target jump' in row.get('motor-command-fault',{}).get('reason',''):row['category']='joint_target_jump'
        else:row['category']='other'
        row['crossing_success_verified']=False
        confirmation=folder/'operator-load-confirmation.json'
        row['operator_reported_support_bearing_weight']=not confirmation.exists()
        row['support_report_source']='Previous user report covering these old runs' if not confirmation.exists() else 'Per-run feet-loaded operator confirmation; no force measurement'
        observation=folder/'operator-observation.json'
        if observation.exists():row['operator_observation']=json.loads(observation.read_text())
        records.append(row)
    counts={k:sum(z['category']==k for z in records) for k in sorted({z['category'] for z in records})}
    report={'physical_trials':len(records),'categories':counts,'successes_verified':0,
        'support_report':'User reports substantial hand/rig weight support in older runs. New per-run feet-loaded confirmations are retained separately. Contact switches do not measure load. The new foot-loaded run also failed its first lift gate, so support alone does not explain the failure.',
        'records':records}
    (a.root/'physical_trial_review.json').write_text(json.dumps(report,indent=2)+'\n')
    fig,ax=plt.subplots(figsize=(10,4.5),layout='constrained')
    gated=[z for z in records if z.get('lateral_error_cm') is not None]
    ax.bar(range(len(gated)),[abs(z['lateral_error_cm']) for z in gated],color='#c75a50',label='Measured DCM error at exit')
    ax.axhline(.4,color='#1b775c',label='Existing lift-off tolerance (4 mm)')
    ax.set_xticks(range(len(gated)),[z['episode'].removeprefix('step-') for z in gated],rotation=35,ha='right')
    ax.set_ylabel('Absolute lateral DCM error (cm)');ax.set_title('Physical trials: first foot stayed down because lift-off gate failed')
    ax.legend();ax.grid(axis='y',alpha=.2);fig.savefig(a.root/'physical_trial_gate_errors.png',dpi=160);plt.close(fig)
    print(json.dumps({'trials':len(records),'categories':counts,'verified_successes':0}))


if __name__=='__main__':main()
