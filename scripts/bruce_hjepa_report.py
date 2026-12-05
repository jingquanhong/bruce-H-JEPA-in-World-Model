"""Summarize completed BRUCE experiments without claiming control success."""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def report(experiment,out):
    audit=json.loads((experiment/'data_audit.json').read_text())
    counts={key:sum(s[key] for s in audit['splits'].values()) for key in ('frames','successes','failures')}
    counts['episodes']=sum(len(s['episodes']) for s in audit['splits'].values())
    counts.update(record_dt_s=.02,domain='free-base Genesis simulation',action_dim=130 if audit['action_space']=='task' else 300)
    summary=dict(status='offline_integration_and_first_experiment_complete',
        expert='preview trajectory planning + contact-aware WBC; not PPO',
        robot_connected_or_enabled_this_stage=False,physical_world_model_crossing_success_verified=False,
        world_model_control_success_rate=None,dataset=counts,dataset_splits=audit['splits'],
        source='https://github.com/kevinghst/H-JEPA',models={},limitations=[
            '13 independent episodes in this first experiment; windows are not independent trials',
            'Only two held-out 5cm-high trajectories, both successes of the existing controller',
            'No closed-loop H-JEPA-controlled physics or robot trial',
            'External simulation camera differs from onboard Orbbec',
            'Real-robot WBC actuator-envelope abort remains unresolved',
            'Finite multiscale candidate scorer, not the upstream top-down gradient solver',
            'Parameter counts differ; this is not a compute-matched benchmark'])
    for name in ('l3_seed42','l1_seed42'):
        folder=experiment/name
        training=json.loads((folder/'training_summary.json').read_text())
        evaluation=json.loads((folder/'evaluation.json').read_text())
        readiness=json.loads((folder/'planning_readiness.json').read_text())
        ranking=json.loads((folder/'ranking_demo.json').read_text())
        names=evaluation['targets_used_only_for_frozen_probes']
        # Explicit names prevent a JSON field-order change from mislabeling units.
        errors=np.array([[r['probe_rollout_rmse'][key] for key in names] for r in evaluation['rollout_by_episode']])
        summary['models'][name]=dict(
            **{k:training[k] for k in ('epochs','parameters','train_clips','validation_clips','span_frames','first_gradient_norms')},
            validation=evaluation['scores']['val'],held_out_5cm_prediction_test=evaluation['scores'].get('test'),
            observed_validation_probe_rmse=evaluation['probe_rmse']['val']['1'],
            validation_rollout_probe_rmse=dict(zip(names,np.sqrt(np.mean(errors**2,axis=0)).tolist())),
            planning_checks=readiness['checks'],planning_decision=ranking['decision'],
            checkpoint=str((folder/'last.pt').resolve()))
    out.mkdir(parents=True,exist_ok=True)
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    labels=['Flat L1','H-JEPA L1','H-JEPA L2','H-JEPA L3']
    for split,delta in [('validation',-.18),('held_out_5cm_prediction_test',.18)]:
        if summary['models']['l1_seed42'][split] is None:
            continue
        values=[summary['models']['l1_seed42'][split]['level1/prediction_over_persistence']]
        values += [summary['models']['l3_seed42'][split][f'level{i}/prediction_over_persistence'] for i in (1,2,3)]
        axes[0].bar(np.arange(4)+delta,values,.36,label='Validation' if split=='validation' else '5cm-height test')
    axes[0].axhline(1.,color='black',linestyle='--',linewidth=1)
    axes[0].set(xticks=range(4),xticklabels=labels,ylabel='Prediction MSE / own persistence MSE',
                title='Below 1 beats persistence within that level')
    axes[0].legend(fontsize=8)
    fields=['right_rear_x_m','left_rear_x_m','right_front_x_m','left_front_x_m']
    for i,name in enumerate(('l1_seed42','l3_seed42')):
        row=summary['models'][name]
        for delta,kind,color,label in [(-.18,'observed_validation_probe_rmse','tab:blue','Observed latent probe'),
                                      (.18,'validation_rollout_probe_rmse','tab:orange','0.24s rollout + probe')]:
            value=1000*max(row[kind][f] for f in fields)
            axes[1].bar(i+delta,value,.36,color=color,label=label if i==0 else None)
            axes[1].annotate(f'{value:.1f}',(i+delta,value),xytext=(0,3),textcoords='offset points',ha='center',fontsize=8)
    axes[1].axhline(10.,color='black',linestyle='--',linewidth=1,label='Observed-probe threshold: 10mm')
    axes[1].set_yscale('log')
    axes[1].set(xticks=[0,1],xticklabels=['Flat JEPA','3-level H-JEPA'],
                ylabel='Worst foot-bound X RMSE (mm; log scale)',title='Position forecasts are not qualified')
    axes[1].legend(fontsize=8,loc='upper right')
    fig.suptitle(f"BRUCE: {counts['episodes']} simulation episodes; no closed-loop improvement claim")
    fig.tight_layout()
    fig.savefig(out/'experiment_results.png',dpi=160)
    plt.close(fig)
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment',type=Path,default=ROOT/'output/bruce_hjepa_20261204/diverse_experiment')
    p.add_argument('--out',type=Path,default=ROOT/'output/bruce_hjepa_20261204')
    a=p.parse_args()
    report(a.experiment,a.out)
