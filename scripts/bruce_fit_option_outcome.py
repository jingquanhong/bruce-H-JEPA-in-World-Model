"""Fit a frozen imagined-outcome readout to matched physical option branches.

Each initial condition supplies four physically executed complete options. The
teacher proposes their commands with model-predicted feedback, not recorded
future commands, then uses the separate physical outcomes as training labels.
"""
import argparse,json,sys
from pathlib import Path
from types import SimpleNamespace
import h5py,numpy as np,torch
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'scripts/data/bruce')]
import bruce_hjepa as b
from native_wbc_private import NativeWBCPrivate
from native_crossing_tasks import NativeCrossingTasks
from hjepa_predictive_feedback import native_estimate,coupled_candidates
from hjepa_option_outcome import EXPERT_OPTIONS,features


def examples(model,cfg,artifact,device,experiment,ctl,split):
    audit=json.loads((experiment/'data_audit.json').read_text());groups={}
    with h5py.File(audit['source']) as raw:metadata=json.loads(raw.attrs['metadata'])['episode_sources']
    rows=[];labels=[];records=[]
    with h5py.File(experiment/f'data/bruce_{split}.h5') as f:
        for ep,source in enumerate(f['source_episode'][:]):
            groups.setdefault(audit['episode_groups'][str(source)],[]).append((ep,int(source)))
        for group,members in groups.items():
            if len(members)!=4:raise ValueError('All four physical options must stay in one split')
            ep,source=members[0];run=Path(metadata[source]['run']);config=SimpleNamespace(**json.loads((run/'result.json').read_text())['arguments'])
            fixture=json.loads(Path(config.fixture).read_text());tasks=NativeCrossingTasks(config,fixture['PLANNER_COMMAND'])
            trace=np.load(run/'trace.npz');states=np.c_[trace['controller_proprio'],trace['state'][:,3:6]]
            current=145
            for tick,p in enumerate(states[:current*10]):
                clock=tick*.002;est,state=native_estimate(p,ctl.estimate,clock)
                if clock>=2. and tasks.plan is None:tasks.prepare(est)
                tasks.update(est,state,clock,active=tasks.plan is not None)
            offset=int(f['ep_offset'][ep]);now=offset+current;start=now-8
            obs={k:f[k][start:now+1] for k in ('pixels','proprio')};past=f['action'][start:now]
            for other,_ in members[1:]:
                off=int(f['ep_offset'][other]);np.testing.assert_allclose(f['proprio'][off+current-8:off+current+1],obs['proprio'],atol=1e-7,rtol=0)
            actions,prediction=coupled_candidates(b,model,cfg,artifact,device,obs,past,tasks,ctl.estimate,2.9,EXPERT_OPTIONS)
            geometry=dict(height=config.height,depth=config.depth,near=config.near,width=config.obstacle_width)
            x=features(prediction,cfg,artifact,geometry,EXPERT_OPTIONS)
            # Read complete physical outcomes only after imagination. Each
            # label belongs to that exact option at this same initial state.
            y=np.array([f['ep_success'][other] for other,_ in members],dtype=int)
            for i,(_,src) in enumerate(members):
                arguments=metadata[src]['arguments'];q=EXPERT_OPTIONS[i]
                assert abs(arguments['clearance']-q['clearance'])<1e-9
                assert abs(arguments.get('constant_task_bias_x',0)-q['bias'][0])<1e-9
                assert abs(arguments.get('constant_task_bias_y',0)-q['bias'][1])<1e-9
            rows.extend(x);labels.extend(y);records.append(dict(group=group,source_episodes=[s for _,s in members],outcomes=y.tolist(),
                prediction=prediction[1].tolist(),geometry=geometry))
    return np.asarray(rows),np.asarray(labels),records


def fit(checkpoint,experiment,out,ctl,objective='mixed_pairwise'):
    import hashlib
    import hjepa_option_outcome
    provenance=dict(checkpoint_sha256=b.digest(checkpoint),data_audit_sha256=b.digest(experiment/'data_audit.json'),
        feature_source_sha256=b.digest(Path(hjepa_option_outcome.__file__)),fit_source_sha256=b.digest(Path(__file__)),objective=objective)
    if out.exists():
        saved=torch.load(out/'outcome_probe.pt',map_location='cpu',weights_only=False)
        if saved.get('fit_provenance')!=provenance:raise ValueError('Existing outcome readout has different provenance; preserve it and use a new directory')
        print('Reusing verified identical outcome readout',out,flush=True);return
    out.mkdir(parents=True,exist_ok=False);model,cfg,artifact,device,_=b.load_checkpoint(checkpoint)
    x,y,train=examples(model,cfg,artifact,device,experiment,ctl,'train');vx,vy,val=examples(model,cfg,artifact,device,experiment,ctl,'val')
    # Ranking pairs are formed only within a matched initial condition, so
    # an easy parent cannot substitute for a better action on a hard parent.
    pairs=[]
    for start in range(0,len(y),4):
        for positive in range(start,start+4):
            for negative in range(start,start+4):
                if y[positive] and not y[negative]:pairs.append((positive,negative))
    mean=x.mean(0);std=np.maximum(x.std(0),1e-6 if objective=='mixed_pairwise' else .01);best=None;reports=[]
    for regularization in ((.01,.1,1.,10.) if objective=='mixed_pairwise' else (.01,.1,1.)):
        design=np.c_[(x-mean)/std,np.ones(len(x))];validation=np.c_[(vx-mean)/std,np.ones(len(vx))]
        penalty=1/(regularization*len(y))
        def loss_and_gradient(weight):
            logits=design@weight;probability=expit(logits)
            loss=np.mean(np.logaddexp(0,logits)-y*logits)+.5*penalty*np.sum(weight[:-1]**2)
            gradient=design.T@(probability-y)/len(y);gradient[:-1]+=penalty*weight[:-1]
            if objective=='mixed_pairwise' and pairs:
                pair_design=np.array([design[a]-design[b] for a,b in pairs]);difference=pair_design@weight
                loss+=np.mean(np.logaddexp(0,-difference))
                gradient+=pair_design.T@(expit(difference)-1)/len(pairs)
            return loss,gradient
        fitted=minimize(loss_and_gradient,np.zeros(design.shape[1]),jac=True,method='L-BFGS-B',options=dict(maxiter=3000,ftol=1e-12))
        if not fitted.success:raise RuntimeError('Outcome readout did not converge: '+fitted.message)
        head=fitted.x;probability=np.clip(expit(validation@head),1e-9,1-1e-9)
        loss=float(-np.mean(vy*np.log(probability)+(1-vy)*np.log(1-probability)))
        positive=vy==1;n1=int(positive.sum());n0=len(vy)-n1
        auc=float((rankdata(probability)[positive].sum()-n1*(n1+1)/2)/(n1*n0))
        top1=int(sum(vy[i+int(np.argmax(probability[i:i+4]))] for i in range(0,len(vy),4)))
        reports.append(dict(C=regularization,validation_top1_physical_successes=top1,validation_parent_groups=len(vy)//4,validation_log_loss=loss,validation_brier=float(np.mean((vy-probability)**2)),
            validation_auc=auc,probabilities=probability.tolist()))
        criterion=(-top1,loss) if objective=='mixed_pairwise' else (loss,)
        if best is None or criterion<best[0]:best=(criterion,head,reports[-1])
    _,head,selected=best
    saved=dict(checkpoint_sha256=b.digest(checkpoint),fit_provenance=provenance,objective=objective,mean=mean,std=std,coefficient=head[:-1],intercept=float(head[-1]),
        expert_options=EXPERT_OPTIONS,train_groups=[r['group'] for r in train],validation_groups=[r['group'] for r in val],
        supervised_outcome_readout=True,not_a_safety_guarantee=True,uses_recorded_future_actions=False)
    torch.save(saved,out/'outcome_probe.pt')
    b.save_json(out/'report.json',dict(selected=selected,candidates=reports,training_samples=len(y),validation_samples=len(vy),
        independent_training_conditions=len(train),independent_validation_conditions=len(val),
        training_pairwise_comparisons=len(pairs),objective=objective,fit_provenance=provenance,
        training_noise_seeds=sorted({int(r['group'].split('_s')[-1]) for r in train}),
        validation_noise_seeds=sorted({int(r['group'].split('_s')[-1]) for r in val}),
        validation_selection='matched-parent top1 physical success, then log loss' if objective=='mixed_pairwise' else 'log loss',
        future_commands='generated by frozen world model coupled to native task feedback; no recorded future',
        supervision='complete physical option success/failure; separate from JEPA dynamics training',train=train,val=val))
    print(str(out),selected,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=ROOT/'output/bruce_hjepa_thesis_20261204')
    p.add_argument('--hierarchy-name',default='mujoco_hierarchy');p.add_argument('--flat-name',default='mujoco_flat')
    p.add_argument('--objective',choices=('mixed_pairwise','binary'),default='mixed_pairwise')
    p.add_argument('--only',choices=('both','hierarchy','flat'),default='both')
    a=p.parse_args();torch.set_num_threads(2)
    fixture=ROOT/'output/bruce_5cm_deployment_20261127/restored_native_balance/complete_fixture.json'
    repo=ROOT/'output/bruce_5cm_deployment_20261127/native_reference_test';ctl=NativeWBCPrivate(repo,json.loads(fixture.read_text()))
    for name,level in [(a.hierarchy_name,3),(a.flat_name,1)]:
        if a.only=='hierarchy' and level!=3:continue
        if a.only=='flat' and level!=1:continue
        experiment=a.root/'models'/name;fit(experiment/f'l{level}_seed42/last.pt',experiment,experiment/'option_outcome',ctl,a.objective)


if __name__=='__main__':main()
