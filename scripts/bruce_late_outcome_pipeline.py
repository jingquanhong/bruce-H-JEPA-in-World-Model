"""Fixed-recipe supervised late risk readouts with a new, isolated test bank.

No PPO, no world-model update, no hardware. A readout is explicitly supervised,
not a self-supervised JEPA success probability or a safety certificate.
"""
import argparse,concurrent.futures,hashlib,json,os,subprocess,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];T=ROOT/'output/bruce_hjepa_thesis_20261204'
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'scripts/data/bruce')]
from obstacle_shapes import shape_spec
from bruce_late_forecast_report import paired_prefix
from late_outcome_features import features,probability
PYTHON='/home/user/miniconda3/envs/nudt/bin/python'


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(out):
    out.mkdir(exist_ok=False)
    stages={}
    for stage,families,heights,seeds in [('calibration',['box'],[.04,.05,.06],[27001,27002,27003,27004]),
                                        ('test',['round','triangular'],[.04,.06],[28001,28002])]:
        directory=out/stage;directory.mkdir();cases=[]
        for family in families:
            for height in heights:
                for seed in seeds:
                    parent=f'{family}_h{round(height*100):02d}_s{seed}'
                    spec=shape_spec(family,height,.05,width=.1)
                    for part in spec['parts']:
                        if part['kind']=='box':part['position'][1]-=.135
                        else:
                            for vertex in part['vertices']:vertex[1]-=.135
                    scene=directory/f'{parent}_scene.json';scene.write_text(json.dumps(spec,indent=2)+'\n')
                    for strategy in ('cross','bypass'):
                        name=parent+'_'+strategy
                        values=json.loads((T/'late_v4_validation/skew_s25003_arguments.json').read_text());e=spec['envelope']
                        values.update(out=str(directory/name),seed=seed,height=e['height'],depth=e['far']-e['near'],
                            near=e['near'],obstacle_width=e['width'],obstacle_spec=str(scene),typed_force_strategy=strategy,
                            typed_outcome_probe=None,motion_aware_imu=True)
                        args=directory/f'{name}_arguments.json';args.write_text(json.dumps(values,indent=2)+'\n')
                        cases.append(dict(id=name,parent=parent,family=family,height=height,seed=seed,strategy=strategy,
                            split=('val' if seed==27004 else 'train') if stage=='calibration' else 'test',
                            arguments=str(args),run=str(directory/name)))
        stages[stage]=cases
    source=list((ROOT/'scripts/data/bruce').glob('*.py'))+[Path(__file__),ROOT/'scripts/bruce_geometry_decoder.py',ROOT/'scripts/bruce_hjepa.py',ROOT/'scripts/bruce_late_forecast_report.py']
    for folder,level in [('multistrategy_hierarchy',3),('multistrategy_flat',1),('mujoco_hierarchy_long',3),('mujoco_flat_long',1)]:
        directory=T/'models'/folder/f'l{level}_seed42'
        source.extend(directory/n for n in ('last.pt','probes.pt','config.yaml','normalizer.pt'))
        if (directory/'hierarchy_state_decoders.pt').exists():source.append(directory/'hierarchy_state_decoders.pt')
    source.extend(out.glob('*/*_arguments.json'));source.extend(out.glob('*/*_scene.json'))
    frozen={str(path):digest(path) for path in source};snap=out/'source_snapshot'
    for path in source:
        if path.suffix=='.py':
            dest=snap/path.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(path.read_bytes())
    protocol=dict(stages=stages,frozen_sha256=frozen,regularization_C=.1,standard_deviation_floor=.01,
        fixed_feature_times_s=[.04,.08,.12,.16,.24],target='Complete physical option success, independently supervised',
        train_parent_groups=9,validation_parent_groups=3,test_parent_groups=8,
        split_rule='All branches in same parent split; train/valbox vs round/tri test; new noise seeds',
        fit_methods=['causal_only','hierarchy','flat'],nominal_rule='Always bypass when route feasible',
        model_training=False,PPO=False,hardware=False,
        test_execution='Paired physical bank; freeze readouts before test execution; score causal pre-action forecasts only',
        test_not_for_hyperparameter_selection=True,previous_evaluation16_used_for_fit=False,
        no_success_threshold=True,no_abstention=True,no_test_retry=True,
        limitations=['Small calibration and only2 test noise-seed clusters','Shape families were examined in earlier studies',
            'Supervised head benefit is separate from JEPA hierarchy benefit','Bank selection is not live policy validation'])
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n');return protocol


def collect(out,stage,cases):
    def one(case):
        run=Path(case['run'])
        if run.exists():raise FileExistsError(run)
        with (out/stage/(case['id']+'.log')).open('x') as log:
            proc=subprocess.run([PYTHON,str(ROOT/'scripts/data/bruce/run_late_forecast_probe_sim.py'),
                '--arguments',case['arguments'],'--out',str(run),'--method','forced_'+case['strategy']],cwd=ROOT,
                env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'),stdout=log,stderr=subprocess.STDOUT)
        result=json.loads((run/'result.json').read_text()) if (run/'result.json').exists() else dict(success=False,outcome='software_error')
        row=dict(case,returncode=proc.returncode,success=result['success'],outcome=result['outcome'])
        (out/stage/(case['id']+'_status.json')).write_text(json.dumps(row,indent=2)+'\n')
        print(stage,case['id'],row['outcome'],flush=True);return row
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:rows=list(pool.map(one,cases))
    if any(r['outcome'] in ('software_error','interrupted') for r in rows):raise ValueError('Software error is not physical failure')
    (out/stage/'summary.json').write_text(json.dumps(dict(results=rows),indent=2)+'\n');return rows


def examples(rows):
    groups={}
    for row in rows:groups.setdefault(row['parent'],{})[row['strategy']]=row
    data={k:[] for k in ('causal_only','hierarchy','flat')};labels=[];records=[]
    for parent,members in groups.items():
        runs=[Path(members[s]['run']) for s in ('cross','bypass')]
        metadata=json.loads((runs[0]/'counterfactual_forecasts.json').read_text());current=round(metadata['clock_s']/.02)
        with np.load(runs[0]/'trace.npz') as left,np.load(runs[1]/'trace.npz') as right,np.load(runs[0]/'forecast_input.npz') as inp,np.load(runs[1]/'forecast_input.npz') as other:
            paired_prefix(left,right,current,[inp,other]);p=inp['proprio'][-1].copy()
        result=json.loads((runs[0]/'result.json').read_text());a=result['arguments']
        geometry=dict(height=a['height'],depth=a['depth'],near=a['near'],width=a['obstacle_width'],y_min=a['obstacle_y_min'],y_max=a['obstacle_y_max'])
        with np.load(runs[0]/'counterfactual_forecasts.npz') as forecast:
            for strategy in ('cross','bypass'):
                data['causal_only'].append(features(p,geometry,strategy))
                for name,model in [('hierarchy','short_hierarchy'),('flat','short_flat')]:
                    if not metadata['models'][model]['strategies'][strategy]['valid']:raise ValueError('Incomplete model bank; no silent dropping')
                    data[name].append(features(p,geometry,strategy,forecast[f'{model}__{strategy}__kinematic_geometry']))
                labels.append(int(members[strategy]['success']));records.append(dict(members[strategy],prefix_identical=True))
    return {k:np.asarray(v) for k,v in data.items()},np.asarray(labels),records


def fit(out,x,y,records,protocol):
    from scipy.optimize import minimize
    from scipy.special import expit
    import torch
    train=np.array([r['split']=='train' for r in records]);val=~train;heads={};reports={}
    if len(np.unique(y[train]))!=2:raise ValueError('Train readout requires both outcome labels')
    for name,values in x.items():
        mean=values[train].mean(0);std=np.maximum(values[train].std(0),protocol['standard_deviation_floor'])
        design=np.c_[(values[train]-mean)/std,np.ones(train.sum())];penalty=1/(protocol['regularization_C']*train.sum())
        def objective(w):
            z=design@w;loss=np.mean(np.logaddexp(0,z)-y[train]*z)+.5*penalty*(w[:-1]@w[:-1])
            grad=design.T@(expit(z)-y[train])/len(z);grad[:-1]+=penalty*w[:-1];return loss,grad
        solved=minimize(objective,np.zeros(design.shape[1]),jac=True,method='L-BFGS-B',options=dict(maxiter=3000))
        if not solved.success:raise RuntimeError(solved.message)
        head=dict(mean=mean,std=std,coefficient=solved.x[:-1],intercept=float(solved.x[-1]),method=name,
            trained_on_groups=sorted({r['parent'] for r in records if r['split']=='train'}),supervised=True,decision_clock_s=2.9)
        heads[name]=head;pred=probability(head,values[val]);reports[name]=dict(validation_brier=float(np.mean((pred-y[val])**2)),
            validation_scores=pred.tolist(),feature_dim=values.shape[1],validation_calibration_established=False)
    payload=dict(heads=heads,protocol_sha256=digest(out/'protocol.json'),test_used_for_fit=False,
        short_hierarchy_checkpoint_sha256=digest(T/'models/multistrategy_hierarchy/l3_seed42/last.pt'),
        short_flat_checkpoint_sha256=digest(T/'models/multistrategy_flat/l1_seed42/last.pt'))
    torch.save(payload,out/'late_outcome_readouts.pt')
    report=dict(train_samples=int(train.sum()),validation_samples=int(val.sum()),train_successes=int(y[train].sum()),
        validation_successes=int(y[val].sum()),methods=reports,test_used=False,hyperparameters_fixed=True,
        validation_used_to_tune=False,training_groups=payload['heads']['hierarchy']['trained_on_groups'])
    (out/'readout_fit.json').write_text(json.dumps(report,indent=2)+'\n');return heads


def compare(out,heads,x,y,records):
    scores={name:probability(head,x[name]) for name,head in heads.items()}
    selections={k:[] for k in [*heads,'always_bypass','height_rule']}
    groups=list(dict.fromkeys(r['parent'] for r in records))
    for parent in groups:
        ids=[i for i,r in enumerate(records) if r['parent']==parent]
        if [records[i]['strategy'] for i in ids]!=['cross','bypass']:raise ValueError('Unexpected paired order')
        for method in selections:
            selected=ids[int(np.argmax(scores[method][ids]))] if method in heads else ids[1 if method=='always_bypass' or records[ids[0]]['height']>.045 else 0]
            selections[method].append(dict(parent=parent,strategy=records[selected]['strategy'],success=bool(y[selected]),
                scores=None if method not in heads else scores[method][ids].tolist(),run=records[selected]['run']))
    metrics={k:dict(successes=sum(r['success'] for r in v),conditions=len(v),selections=v,
        brier=None if k not in heads else float(np.mean((scores[k]-y)**2))) for k,v in selections.items()}
    report=dict(methods=metrics,oracle_feasible=sum(any(y[i] for i,r in enumerate(records) if r['parent']==parent) for parent in groups),
        conditions=len(groups),test_noise_seed_clusters=2,head_sha256=digest(out/'late_outcome_readouts.pt'),
        labels_used_for_selection=False,selection_type='Counterfactual paired-bank evaluation; not a new live policy rollout',
        no_hierarchy_superiority_claim=True,overall_project_complete=False,hardware=False,PPO=False)
    (out/'test_comparison.json').write_text(json.dumps(report,indent=2)+'\n');return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();out=a.out.resolve()
    if not out.is_relative_to(ROOT):raise ValueError('Workspace output required')
    protocol=prepare(out)
    def status(stage,**kw):(out/'status.json').write_text(json.dumps(dict(stage=stage,overall_project_complete=False,hardware=False,**kw),indent=2)+'\n')
    status('collecting24calibration_branches');calibration=collect(out,'calibration',protocol['stages']['calibration'])
    x,y,records=examples(calibration);status('fitting_fixed_recipe_readouts');heads=fit(out,x,y,records,protocol)
    # Explicit wall-clock ordering: weights and their hash exist before any
    # held-out test physical execution, not just before reporting test metrics.
    frozen_head=digest(out/'late_outcome_readouts.pt');status('readouts_frozen_before_test_execution',head_sha256=frozen_head)
    test=collect(out,'test',protocol['stages']['test']);tx,ty,trecords=examples(test)
    if digest(out/'late_outcome_readouts.pt')!=frozen_head:raise ValueError('Readout changed during test')
    comparison=compare(out,heads,tx,ty,trecords)
    changed=[name for name,sha in protocol['frozen_sha256'].items() if digest(name)!=sha]
    if changed:raise ValueError('Frozen sources changed: '+str(changed))
    from export_native_crossing_hjepa import export
    for stage,rows,partition in [('calibration',calibration,'supervised_readout_calibration_only;9train3valgroups'),('test',test,'evaluation_only_do_not_train')]:
        data=T/'dataset'/f'late_outcome_{stage}_{len(rows)}.h5';export([Path(r['run']) for r in rows],data,allowed_strategies=('cross','bypass'))
        card=data.with_suffix('.json');meta=json.loads(card.read_text());meta.update(partition=partition,
            groups={r['run']:dict(parent=r['parent'],split=r['split']) for r in rows},world_model_updated=False)
        card.write_text(json.dumps(meta,indent=2)+'\n')
    status('complete_bounded_readout_experiment',source_integrity=True,head_sha256=frozen_head,methods={k:v['successes'] for k,v in comparison['methods'].items()})
    print(json.dumps(comparison,indent=2),flush=True)


if __name__=='__main__':main()
