"""Audit a pre-action forecast bank without treating forecast tests as policies."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT/'scripts/data/bruce')]
import bruce_hjepa as b


def physical_targets(trace, current, horizon=48):
    """next_qpos[k] and foot_bounds[k] are at (k+1)*20ms, not k*20ms."""
    q = trace['next_qpos'][current:current+horizon]
    bounds = trace['foot_bounds'][current:current+horizon]
    tilt = np.degrees(np.arccos(np.clip(1-2*np.square(q[:,4:6]).sum(axis=1), -1, 1)))
    return np.c_[q[:,0], tilt, bounds[:,:,0,0], bounds[:,:,1,0], bounds[:,:,0,2]]


def paired_prefix(cross, bypass, current, inputs):
    checks = {key: np.array_equal(cross[key][:current*10], bypass[key][:current*10])
              for key in ('state', 'truth_robot_state', 'tasks', 'motor_request', 'controller_proprio')}
    checks.update({key: np.array_equal(inputs[0][key], inputs[1][key])
                   for key in ('pixels', 'proprio', 'past_actions')})
    if not all(checks.values()):
        raise ValueError('Counterfactual histories differ: '+str(checks))
    return checks


def evaluate(suite):
    protocol = json.loads((suite/'protocol.json').read_text())
    summary = json.loads((suite/'summary.json').read_text())
    if not summary['source_integrity']:
        raise ValueError('Frozen input integrity failed')
    for name, sha in protocol['frozen_sha256'].items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != sha:
            raise ValueError('Frozen dependency changed: '+name)
    rows = summary['results']
    software = [r for r in rows if r['outcome'] in ('software_error', 'interrupted')]
    if software:
        raise ValueError('Resolve or separately archive software failures before physical export: '+str(software))
    groups = {}
    for row in rows:
        groups.setdefault(row['parent'], {})[row['strategy']] = row
    records = []; prefix = []; physical = []; invalid = []
    prediction_curves = []
    for parent, members in groups.items():
        if set(members) != {'cross', 'bypass'}:
            raise ValueError('Incomplete paired parent')
        runs = [Path(members[s]['run']) for s in ('cross', 'bypass')]
        metadata = json.loads((runs[0]/'counterfactual_forecasts.json').read_text())
        current = round(metadata['clock_s']/.02)
        if abs(current*.02-metadata['clock_s']) > 1e-7:
            raise ValueError('Decision is not aligned with 50Hz archive')
        traces = [np.load(run/'trace.npz') for run in runs]
        inputs = [np.load(run/'forecast_input.npz') for run in runs]
        prefix.append(dict(parent=parent, checks=paired_prefix(*traces, current, inputs), passed=True))
        truths = [physical_targets(trace, current) for trace in traces]
        with np.load(runs[0]/'counterfactual_forecasts.npz') as forecast:
            for strategy, run, trace, truth in zip(('cross', 'bypass'), runs, traces, truths):
                result = json.loads((run/'result.json').read_text())
                if result['success'] and strategy == 'bypass' and not result['strategy'].get('qualified_bypass'):
                    raise ValueError('Crossing cannot count as bypass')
                physical.append(dict(members[strategy], max_tilt_deg=result['max_tilt_deg'],
                    zero_root_force=bool(np.max(np.abs(trace['physics'][:,3])) < 1e-7),
                    peak_motor_speed_rad_s=float(trace['physics'][:,1].max()),
                    absent_contacts_with_over_1N=result.get('contact_force_audit',{}).get('absent_contact_points_with_over_1N_requested'),
                    target_steps_available=len(truth), qualified_bypass=result['strategy'].get('qualified_bypass'),
                    video=str(run/'execution.mp4')))
            for name, model in metadata['models'].items():
                for strategy, truth in zip(('cross','bypass'), truths):
                    status = model['strategies'][strategy]
                    if not status['valid']:
                        invalid.append(dict(parent=parent, model=name, strategy=strategy, **status));continue
                    key = f'{name}__{strategy}__'
                    other = 'bypass' if strategy == 'cross' else 'cross'
                    for horizon_s in ([.24] if name.startswith('short') else [.24,.48,.96]):
                        for decoder in ('kinematic', 'coarse'):
                            # Short H/flat use the identical deterministic URDF
                            # decoder. Long H/flat use frozen train-only probes
                            # on a common 80ms grid; lineages are not pooled.
                            if decoder == 'kinematic' and horizon_s > .24:
                                continue
                            dt = .02 if decoder == 'kinematic' else .02*2**(model['levels']-1)
                            prediction = forecast[key+decoder+'_geometry']
                            stride = round(dt/.02)
                            target = truth[stride-1::stride]
                            cv = forecast['constant_velocity'][stride-1::stride]
                            n = round(horizon_s/dt)
                            if len(target)<n or len(prediction)<n:
                                records.append(dict(parent=parent, model=name, strategy=strategy,
                                    decoder=decoder, horizon_s=horizon_s, censored=True,
                                    available_target_steps=len(target), required_steps=n));continue
                            indices = np.arange(n)
                            # Use 80ms comparison times for all coarse probes,
                            # even for the single-level 20ms model.
                            if decoder == 'coarse':
                                indices = indices[round(.08/dt)-1::round(.08/dt)]
                            predicted = prediction[indices]
                            target = target[indices];cv = cv[indices]
                            other_status = model['strategies'][other]
                            mse = np.mean((predicted-target)**2,axis=0)
                            cve = np.mean((cv-target)**2,axis=0)
                            row = dict(parent=parent,seed=members[strategy]['seed'],model=name,strategy=strategy,
                                decoder=decoder,horizon_s=horizon_s,censored=False,points=len(indices),
                                mse=mse.tolist(),constant_velocity_mse=cve.tolist(),
                                predicted_peak_tilt_deg=float(predicted[:,1].max()),
                                actual_peak_tilt_deg=float(target[:,1].max()))
                            if other_status['valid']:
                                wrong = forecast[f'{name}__{other}__{decoder}_geometry'][indices]
                                row['permuted_branch_mse']=np.mean((wrong-target)**2,axis=0).tolist()
                            records.append(row)
                            prediction_curves.append(dict(parent=parent,model=name,strategy=strategy,decoder=decoder,
                                horizon_s=horizon_s, future_s=((indices+1)*dt).tolist(),
                                prediction=predicted.tolist(),truth=target.tolist(),constant_velocity=cv.tolist()))
        for file in traces+inputs:file.close()
    metrics = {}
    for row in records:
        if row['censored']:continue
        key=f"{row['model']}/{row['decoder']}/{row['horizon_s']}"
        metrics.setdefault(key,[]).append(row)
    aggregates={}
    for key, values in metrics.items():
        # Both branches contribute equally inside each parent, then parents
        # equally; do not overweight a longer surviving execution.
        parents=sorted({v['parent'] for v in values})
        def equal_parent(field):
            return np.mean([np.mean([v[field] for v in values if v['parent']==p and field in v],axis=0)
                            for p in parents if any(field in v for v in values if v['parent']==p)],axis=0)
        mse=equal_parent('mse');cv=equal_parent('constant_velocity_mse')
        wrong=equal_parent('permuted_branch_mse')
        aggregates[key]=dict(parents=len(parents),branches=len(values),
            equal_parent_rmse=dict(zip(b.PROBE_NAMES,np.sqrt(mse).tolist())),
            constant_velocity_rmse=dict(zip(b.PROBE_NAMES,np.sqrt(cv).tolist())),
            permuted_branch_rmse=dict(zip(b.PROBE_NAMES,np.sqrt(wrong).tolist())),
            foot_action_sensitivity_ratio=float(np.mean(wrong[2:])/max(1e-12,np.mean(mse[2:]))))
    by_strategy={}
    for strategy in ('cross','bypass'):
        subset=[r for r in physical if r['strategy']==strategy]
        by_strategy[strategy]=dict(trials=len(subset),successes=sum(r['success'] for r in subset),
            outcomes=dict(Counter(r['outcome'] for r in subset)),
            by_height={str(h):dict(trials=sum(r['height']==h for r in subset),
                successes=sum(r['success'] for r in subset if r['height']==h)) for h in (.04,.06)})
    differential=[]
    for parent,members in groups.items():
        differential.append(dict(parent=parent,cross=members['cross']['success'],bypass=members['bypass']['success'],
            different_outcome=members['cross']['success'] != members['bypass']['success']))
    report=dict(physical=by_strategy,records=physical,prefix_audit=prefix,prefix_all_passed=True,
        source_integrity=True,independent_noise_seed_clusters=2,parent_conditions=len(groups),
        differential_parents=differential,forecast_metrics=aggregates,forecast_invalid=invalid,
        forecast_censored=[r for r in records if r['censored']],metrics_by_parent=records,
        zero_root_force=all(r['zero_root_force'] for r in physical),
        all_absent_contact_force_checks_pass=all(r['absent_contacts_with_over_1N']==0 for r in physical),
        overall_project_complete=False,trained=False,hardware=False,
        limitations=['Paired branch bank is not a new closed-loop policy success trial',
            'Only two independent noise-seed clusters; no significance or population-rate claim',
            'Shape families were studied before; new seeds are not untouched-family generalization',
            'Short and long model training lineages differ; compare hierarchy/flat within each pair',
            'The .96s forecast cannot see the complete 7s option or final3s standing hold',
            'Invalid predictions and censored targets are retained; no terminal padding',
            'No complete-option outcome fitting or post-hoc scorer tuning on this bank'])
    (suite/'statistics.json').write_text(json.dumps(report,indent=2)+'\n')
    (suite/'forecast_curves.json').write_text(json.dumps(prediction_curves)+'\n')
    return report


def plot(suite, report):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(12,4))
    colors=['#1769aa','#ef8a17','#448c4a']
    for ax,(decoder,horizon,title,names) in zip(axes,[
        ('kinematic',.24,'Short models: 0.24 s',['short_hierarchy','short_flat']),
        ('coarse',.96,'Long models: 0.96 s',['long_hierarchy','long_flat']),
        ('kinematic',.24,'Tilt prediction: 0.24 s',['short_hierarchy','short_flat'])]):
        columns=[2,3,6,7] if ax is not axes[2] else [1]
        labels=['R rear','L rear','R bottom','L bottom'] if len(columns)>1 else ['Tilt']
        for j,name in enumerate(names):
            values=report['forecast_metrics'].get(f'{name}/{decoder}/{horizon}')
            if values:
                v=[values['equal_parent_rmse'][b.PROBE_NAMES[k]] for k in columns]
                ax.bar(np.arange(len(columns))+(j-.5)*.25,np.array(v)*(1000 if len(columns)>1 else 1),.25,label=name,color=colors[j])
        baseline=report['forecast_metrics'].get(f'{names[0]}/{decoder}/{horizon}')
        if baseline:
            v=[baseline['constant_velocity_rmse'][b.PROBE_NAMES[k]] for k in columns]
            ax.plot(np.arange(len(columns)),np.array(v)*(1000 if len(columns)>1 else 1),'ko',label='constant velocity')
        ax.set_xticks(np.arange(len(columns)),labels);ax.set_title(title);ax.set_ylabel('RMSE (mm)' if len(columns)>1 else 'RMSE (degrees)');ax.grid(axis='y',alpha=.2)
    axes[0].legend(fontsize=7);axes[1].legend(fontsize=7)
    fig.suptitle('Shared-prefix counterfactual forecasts; 8 parents / 2 noise seeds; no policy superiority claim',fontsize=11)
    fig.tight_layout();fig.savefig(suite/'forecast_comparison.png',dpi=160);fig.savefig(suite/'forecast_comparison.pdf');plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('suite',type=Path);p.add_argument('--export',action='store_true');a=p.parse_args()
    report=evaluate(a.suite);plot(a.suite,report)
    if a.export:
        from export_native_crossing_hjepa import export
        data=a.suite.parent/'dataset/evaluation_late_counterfactual_16.h5'
        export([Path(row['run']) for row in report['records']],data,allowed_strategies=('cross','bypass'))
        card=data.with_suffix('.json');meta=json.loads(card.read_text())
        meta.update(partition='evaluation_only_do_not_train',protocol=str((a.suite/'protocol.json').resolve()),
            parent_conditions=8,independent_noise_seed_clusters=2,model_forecasts_generated_before_execution=True,
            policy_success_measured=False,paired_physical_expert_bank=True)
        card.write_text(json.dumps(meta,indent=2)+'\n')
    text='07:23接续：同前缀跨越/绕行预测对照\n'
    text+='\n'.join(f"{k}：{v['successes']}/{v['trials']}，分高度{v['by_height']}" for k,v in report['physical'].items())
    text+=f"\n八个配对条件中，结果不同的条件：{sum(r['different_outcome'] for r in report['differential_parents'])}。所有动作前观测和控制前缀逐项一致。\n"
    text+='四模型的双分支预测均发生在实际动作之前，不输入未来物理状态或未来录制指令；统计完成后才读取未来真值。短模型0.24s用同一URDF几何读出，长模型0.96s用冻结训练集线性探针。长短训练谱系不同，不能把差异都归因于时域。\n'
    text+='该批是配对专家和预测诊断，不冒充新规划器成功率；只有两个共享噪声种子，不宣称显著性。数据全部evaluation-only，成功失败均保留；完整指标和预测曲线见statistics.json、forecast_curves.json。没有PPO或真机操作，项目总体研究目标仍未全部建立。\n'
    (a.suite/'预测与物理对照说明.txt').write_text(text)
    print(json.dumps(dict(physical=report['physical'],differential=sum(r['different_outcome'] for r in report['differential_parents']),
        invalid=len(report['forecast_invalid']),censored=len(report['forecast_censored']),prefix_all_passed=True),indent=2))


if __name__=='__main__':main()
