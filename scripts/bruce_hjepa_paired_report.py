"""Select a paired-data H-JEPA by validation only and report physical units."""
import argparse
import json
from pathlib import Path
import numpy as np
import bruce_hjepa as b

DEFAULT_ROOT=b.ROOT/'output/bruce_hjepa_paired_20261204'


def rollout_rmse(evaluation):
    error=np.asarray([[r['probe_rollout_rmse'][key] for key in b.PROBE_NAMES]
                      for r in evaluation['rollout_by_episode']])
    return dict(zip(b.PROBE_NAMES,np.sqrt(np.mean(error**2,0)).tolist()))


def select(root):
    candidates={}
    for kind in ('residual','absolute'):
        folder=root/(kind+'_experiment')/'l3_seed42'
        if not (folder/'training_summary.json').exists():raise ValueError('Training is not complete')
        evaluation=json.loads((folder/'evaluation.json').read_text())
        if 'test' in evaluation['scores']:raise ValueError('Selection must use validation-only evaluations')
        error=rollout_rmse(evaluation)
        # Predefined physical tolerances, identical for both candidates.
        score=max(error[key] for key in b.PROBE_NAMES[2:6])/.015
        score+=max(error[key] for key in b.PROBE_NAMES[6:8])/.01
        score+=error['tilt_deg']/3.
        candidates[kind]=dict(validation_score=score,validation_rollout_rmse=error,
            checkpoint=str((folder/'last.pt').resolve()),checkpoint_sha256=b.digest(folder/'last.pt'))
    chosen=min(candidates,key=lambda k:candidates[k]['validation_score'])
    result=dict(selection_inputs='validation forecasts only; no test observations or scores',
                score='max foot-X RMSE / 15mm + max foot-Z RMSE / 10mm + tilt RMSE / 3deg',
                selected_model=chosen,candidates=candidates,hardware_execution_approved=False)
    b.save_json(root/'model_selection.json',result)
    return result


def report(root):
    selection=json.loads((root/'model_selection.json').read_text())
    rows={}
    for kind,choice in selection['candidates'].items():
        folder=root/(kind+'_experiment')/'l3_seed42'
        evaluation=json.loads((folder/'evaluation.json').read_text())
        row=dict(validation_rollout_rmse=rollout_rmse(evaluation),
                 observed_validation_rmse=evaluation['probe_rmse']['val']['1'],
                 latent_scores=evaluation['scores'],
                 readiness=json.loads((folder/'planning_readiness.json').read_text()),
                 ranking=json.loads((folder/'ranking_demo.json').read_text()))
        paired=root/f'paired_val_{kind}.json'
        if paired.exists():row['paired_validation']=json.loads(paired.read_text())
        swing=root/f'clearance_val_{kind}.json'
        if swing.exists():row['clearance_validation']=json.loads(swing.read_text())
        rows[kind]=row
    collection=json.loads((root/'collection/collection_results.json').read_text())
    data=json.loads((root/'residual_experiment/data_audit.json').read_text())
    prefix=json.loads((root/'paired_prefix_audit.json').read_text())
    result=dict(status='paired_world_model_experiment_complete',
        dataset=dict(trajectories=sum(len(x['episodes']) for x in data['splits'].values()),
            frames=sum(x['frames'] for x in data['splits'].values()),
            successes=sum(x['successes'] for x in data['splits'].values()),
            failures=sum(x['failures'] for x in data['splits'].values()),
            new_paired_trajectories=collection['completed'],new_shared_initial_states=len(prefix),
            independent_unit='shared-initial-state group, not branch trajectory or window'),
        model_selection=selection,models=rows,
        model_inputs='RGB64 + 35 causal proprio/estimated-pose coordinates + 130 task commands',
        predicted_pose_decoder='fixed URDF kinematics; no simulator truth input',
        fine_level_training_horizon_s=.24,fine_level_validation_horizon_s=.24,
        hardware_connected_or_enabled=False,world_model_control_trial=False,
        limitations=['Recorded closed-loop future task commands, not an online proposal generator',
            'New 5cm-height test branches share one initial state',
            'No demonstrated increase in closed-loop crossing success',
            'Motor torque/fault risk is not fully described by foot geometry',
            'External fixed camera, not the onboard Orbbec viewpoint'])
    test=root/'clearance_test_selected.json'
    if test.exists():result['selected_clearance_test']=json.loads(test.read_text())
    test=root/'paired_test_selected.json'
    if test.exists():result['selected_paired_test']=json.loads(test.read_text())
    short=root/'ranking_short.json'
    if short.exists():result['short_horizon_ranking']=json.loads(short.read_text())
    b.save_json(root/'summary.json',result)
    plot(root,result)
    return result


def plot(root,result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    x=np.arange(2);names=['Absolute','Residual']
    for offset,field,color,label in [(-.18,'observed_validation_rmse','tab:blue','Current observed geometry'),
                                     (.18,'validation_rollout_rmse','tab:orange','0.24s forecast')]:
        values=[1000*max(result['models'][kind][field][key] for key in b.PROBE_NAMES[2:6])
                for kind in ('absolute','residual')]
        axes[0].bar(x+offset,values,.36,color=color,label=label)
        for xi,yi in zip(x+offset,values):axes[0].annotate(f'{yi:.1f}',(xi,yi),ha='center',va='bottom',fontsize=8)
    axes[0].axhline(15.,color='black',linestyle='--',lw=1)
    axes[0].set(xticks=x,xticklabels=names,ylabel='Worst foot X RMSE (mm)',title='Same paired data, pose input and decoder')
    axes[0].legend(fontsize=7)
    for kind in ('absolute','residual'):
        source=root/(kind+'_experiment')/'l3_seed42/metrics.jsonl'
        records=[json.loads(line) for line in source.read_text().splitlines()]
        axes[1].plot([r['epoch'] for r in records],[r['train']['loss'] for r in records],label=kind)
    axes[1].set(xlabel='Epoch',ylabel='Training objective',title='H-JEPA prediction + SIGReg')
    axes[1].legend(fontsize=8)
    selected=result['model_selection']['selected_model'];swing=result['models'][selected].get('clearance_validation')
    if swing and swing['results']:
        first=swing['results'][0];truth=np.asarray(first['truth']);pred=np.asarray(first['prediction']);t=.02*np.arange(1,truth.shape[1]+1)
        for i,label in enumerate(['reference clearance','low clearance']):
            color=['tab:blue','tab:red'][i]
            axes[2].plot(t,1000*truth[i,:,7],color=color,label=label+' recorded')
            axes[2].plot(t,1000*pred[i,:,7],'--',color=color,label=label+' forecast')
    axes[2].set(xlabel='Future time (s)',ylabel='Left foot bottom Z (mm)',title='Same observed start; two different commands')
    axes[2].legend(fontsize=7)
    fig.suptitle('Paired H-JEPA forecast study; no world-model-controlled crossing claim',fontsize=11)
    fig.tight_layout();fig.savefig(root/'results.png',dpi=150);plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('select','report'))
    p.add_argument('--root',type=Path,default=DEFAULT_ROOT);a=p.parse_args()
    select(a.root) if a.action=='select' else report(a.root)
