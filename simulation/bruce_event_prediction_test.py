"""Independent frozen event-head evaluation on shared rule-run observations."""

from tools.project_paths import relocate as relocate_recorded_paths
import json
from pathlib import Path

import numpy as np
import torch

import bruce_step_worldmodel as w
from bruce_common_capture_skill_data import normalize_actions, semantic_boundaries, next_unknown_clock
from bruce_contact_event_model import stable_changes, event_targets, features, design
from bruce_contact_event_verification import write


def source_windows(cases):
    result=[]
    for case in cases:
        if case['variant']!='rule':continue
        run=Path(case['run'])
        raw=dict(np.load(run/'step_observations.npz'))
        events=[json.loads(line) for line in (run/'step_decisions.jsonl').read_text().splitlines()]
        args=relocate_recorded_paths(json.loads(Path(case['arguments']).read_text()))
        outcome=relocate_recorded_paths(json.loads((run/'result.json').read_text()))
        descriptors=[normalize_actions(np.load(run/f'step_decision_{i:03d}.npz')['actions'],e,args)[e['selected']]
                     for i,e in enumerate(events)]
        boundaries=semantic_boundaries(events,descriptors,outcome)
        changes=stable_changes(raw['clock'],raw['state'])
        for i,e in enumerate(events):
            d=dict(np.load(run/f'step_decision_{i:03d}.npz'))
            action=descriptors[i]
            boundary=next_unknown_clock(i,events,boundaries,raw['clock'][-1])
            horizon=.96 if np.allclose(action[7:10],0.) and action[15]>.5 else 3.2
            target,mask=event_targets(raw['clock'],raw['state'],changes,e['clock'],boundary,d['origin'],horizon)
            if mask.any():
                result.append(dict(seed=case['seed'],run=str(run),decision=i,data=d,action=action,
                    target=target,mask=mask,family=case['family']))
    return result


def predict(head,x):
    values=[]
    for j in range(4):
        a=design(x[j:j+1],head['mean'][j],head['std'][j])
        values.append((a@head['coefficients'][j].mean(0)*head['ystd'][j]+head['ymean'][j])[0])
    return np.stack(values)


def metrics(prediction,truth,mask,seeds):
    result=[]
    for j in range(4):
        valid=mask[:,j]
        if not valid.any():
            result.append(dict(event=j+1,windows=0,time_MAE_s=None,foot_RMSE_m=None,
                               contact_accuracy=None,seed_groups=0));continue
        p,t=prediction[valid,j],truth[valid,j]
        result.append(dict(event=j+1,windows=int(valid.sum()),seed_groups=len(np.unique(seeds[valid])),
            time_MAE_s=float(np.abs(p[:,0]-t[:,0]).mean()),
            foot_RMSE_m=float(np.sqrt(np.mean((p[:,32:38]-t[:,32:38])**2)*3)),
            contact_accuracy=float(np.mean((p[:,24:26]>.5)==(t[:,24:26]>.5)))))
    return result


def paired_bootstrap(predictions,truth,mask,seeds,event=2):
    # Paired noise-seed cluster resampling, not frames as independent samples.
    valid=mask[:,event]
    clusters=np.unique(seeds[valid])
    if len(clusters)<2:return dict(available=False,reason='Insufficient event-covered seed clusters')
    squared={name:np.mean((p[:,event,32:38]-truth[:,event,32:38])**2,axis=1)*3
             for name,p in predictions.items()}
    rng=np.random.default_rng(20261207)
    comparisons={}
    for name in predictions:
        if name=='scaled_h':continue
        values=[]
        for _ in range(2000):
            chosen=rng.choice(clusters,size=len(clusters),replace=True)
            ids=np.concatenate([np.flatnonzero(valid&(seeds==s)) for s in chosen])
            values.append(float(np.sqrt(squared['scaled_h'][ids].mean())-np.sqrt(squared[name][ids].mean())))
        comparisons[name]=dict(foot_RMSE_difference_m=float(np.sqrt(squared['scaled_h'][valid].mean())-
            np.sqrt(squared[name][valid].mean())),paired_seed_bootstrap95_m=np.quantile(values,[.025,.975]).tolist())
    return dict(available=True,event=event+1,seed_clusters=len(clusters),resamples=2000,
        note='Exploratory noise-seed cluster intervals; only four shape constructions, not population-level shape guarantee',
        comparisons=comparisons)


def evaluate(cases,representation,out):
    windows=source_windows(cases)
    if not windows:
        report=dict(available=False,reason='No eligible observed contact targets; all raw failures retained')
        write(out/'prediction_test.json',report);return report
    torch.set_num_threads(1)
    variants=['original_h','scaled_h','scaled_l1','physical_h','scaled_flat']
    heads={name:dict(np.load(representation/'models'/name/('flat.npz' if name=='scaled_flat' else 'hierarchy.npz')))
           for name in variants}
    predictions={name:[] for name in variants}
    metadata=[]
    for architecture in ['hierarchy','flat']:
        parent,artifact,device,_=w.load_parent(architecture)
        for window in windows:
            d=window['data']
            z=w.encode(parent,artifact,device,d['pixels'],d['proprio'],architecture)
            z={k:v.cpu().numpy() for k,v in z.items()}
            if architecture=='hierarchy':
                low=w.encode(parent,artifact,device,d['pixels'],d['proprio'],'flat')[2].cpu().numpy()
                levels={'original_h':z,'scaled_h':z,'scaled_l1':{2:low,3:low},
                        'physical_h':{k:np.zeros_like(v) for k,v in z.items()}}
            else:levels={'scaled_flat':z}
            for name,latent in levels.items():
                x=np.stack([features(d['context'],latent[2 if j<2 else 3],window['action'])[0] for j in range(4)])
                predictions[name].append(predict(heads[name],x))
        del parent;torch.cuda.empty_cache()
    predictions={k:np.stack(v) for k,v in predictions.items()}
    truth=np.stack([r['target'] for r in windows]);mask=np.stack([r['mask'] for r in windows])
    seeds=np.array([r['seed'] for r in windows])
    for row in windows:
        metadata.append({k:row[k] for k in ['seed','run','decision','family']})
    np.savez_compressed(out/'independent_event_predictions.npz',truth=truth,mask=mask,seeds=seeds,
                        **predictions)
    write(out/'independent_event_prediction_sources.json',metadata)
    result=dict(metrics={k:metrics(v,truth,mask,seeds) for k,v in predictions.items()},
        paired_third_event=paired_bootstrap(predictions,truth,mask,seeds),
        common_observation_policy='Frozen strong-rule trajectories, identical observations and targets for every head',
        windows=len(windows),source_runs=len({r['run'] for r in windows}),
        outcome_label_loss=False,test_used_for_fit_or_calibration=False,all_failures_censored_not_padded=True,
        not_inferred_control_benefit=True)
    write(out/'prediction_test.json',result)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,1,figsize=(11,7),constrained_layout=True)
    for ax,key,unit in zip(axes,['foot_RMSE_m','time_MAE_s'],['Foot RMSE (mm)','Event time MAE (ms)']):
        for i,name in enumerate(variants):
            ax.bar(np.arange(1,5)+(i-2)*.15,
                   [np.nan if r[key] is None else r[key]*1000 for r in result['metrics'][name]],
                   width=.14,label=name)
        ax.set(xticks=[1,2,3,4],xlabel='Next observed contact event',ylabel=unit)
        ax.grid(axis='y',alpha=.2)
    axes[0].legend(ncol=3,fontsize=8)
    fig.suptitle('Frozen prediction test: same independent rule observations for all heads')
    fig.savefig(out/'independent_event_prediction.png',dpi=170);plt.close(fig)
    return result
