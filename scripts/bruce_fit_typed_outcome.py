"""Fit complete-option labels from shared pre-transfer histories, no test fit."""
import argparse,json,sys
from pathlib import Path
from types import SimpleNamespace
import h5py,numpy as np,torch
from scipy.optimize import minimize
from scipy.special import expit
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'scripts/data/bruce')]
import bruce_hjepa as b
from native_wbc_private import NativeWBCPrivate
from typed_strategy_tasks import TypedStrategyTasks
from hjepa_predictive_feedback import native_estimate
from hjepa_typed_strategy import typed_features,imagine_strategies


def examples(model,cfg,artifact,device,experiment,ctl,split):
    audit=json.loads((experiment/'data_audit.json').read_text())
    with h5py.File(audit['source']) as raw:metadata=json.loads(raw.attrs['metadata'])['episode_sources']
    rows=[];labels=[];records=[]
    with h5py.File(experiment/f'data/bruce_{split}.h5') as f:
        groups={}
        for ep,source in enumerate(f['source_episode'][:]):
            group=audit['episode_groups'][str(source)]
            if group.startswith('typed_'):groups.setdefault(group,[]).append((ep,int(source)))
        for group,members in groups.items():
            if len(members)!=2:raise ValueError('Both expert strategies must share a split')
            ep,source=members[0];run=Path(metadata[source]['run'])
            result=json.loads((run/'result.json').read_text());config=SimpleNamespace(**result['arguments'])
            fixture=json.loads(Path(config.fixture).read_text());tasks=TypedStrategyTasks(config,fixture['PLANNER_COMMAND'])
            trace=np.load(run/'trace.npz');states=np.c_[trace['controller_proprio'],trace['state'][:,3:6]]
            current=100
            for tick,p in enumerate(states[:current*10]):
                est,state=native_estimate(p,ctl.estimate,tick*.002)
                tasks.update(est,state,tick*.002,active=False)
            est,state=native_estimate(states[current*10],ctl.estimate,2.);tasks.prepare(est)
            offset=int(f['ep_offset'][ep]);now=offset+current
            obs={k:f[k][now-8:now+1] for k in ('pixels','proprio')};past=f['action'][now-8:now]
            outcome={}
            codec_mae=[]
            for other,src in members:
                off=int(f['ep_offset'][other]);np.testing.assert_array_equal(f['proprio'][off+current-8:off+current+1],obs['proprio'])
                np.testing.assert_array_equal(f['action'][off+current-8:off+current],past)
                # libx264's temporal encoding can slightly change decoded
                # RGB despite byte-identical physical histories. Use one
                # shared image history for both imagined options; never let
                # branch-specific codec artifacts act as outcome features.
                difference=abs(f['pixels'][off+current-8:off+current+1].astype(float)-obs['pixels'].astype(float))
                codec_mae.append(float(difference.mean()))
                if difference.mean()>1.:raise ValueError('Paired visual histories differ beyond codec tolerance')
                outcome[metadata[src]['strategy']['type']]=int(f['ep_success'][other])
            actions,predictions,clones,names,rejected=imagine_strategies(b,model,cfg,artifact,device,obs,past,tasks,ctl.estimate,2.)
            if not names:records.append(dict(group=group,rejected=rejected));continue
            geometry=dict(height=config.height,depth=config.depth,near=config.near,width=config.obstacle_width,
                y_min=config.obstacle_y_min,y_max=config.obstacle_y_max)
            rows.extend(typed_features(predictions,cfg,artifact,geometry,names));labels.extend([outcome[n] for n in names])
            records.append(dict(group=group,strategies=names,outcomes=[outcome[n] for n in names],rejected=rejected,
                prefix_identical=True,RGB_bit_identical=False,shared_history_used_for_all_candidates=True,
                RGB_codec_difference_mae=codec_mae,decision_clock=2.,future_physics_used=False))
    return np.asarray(rows),np.asarray(labels),records


def fit(checkpoint,experiment,out):
    out.mkdir(parents=True,exist_ok=False);model,cfg,artifact,device,_=b.load_checkpoint(checkpoint)
    fixture=ROOT/'output/bruce_5cm_deployment_20261127/restored_native_balance/complete_fixture.json'
    ctl=NativeWBCPrivate(ROOT/'output/bruce_5cm_deployment_20261127/native_reference_test',json.loads(fixture.read_text()))
    x,y,train=examples(model,cfg,artifact,device,experiment,ctl,'train')
    vx,vy,val=examples(model,cfg,artifact,device,experiment,ctl,'val')
    mean=x.mean(0);std=np.maximum(x.std(0),.01)
    design=np.c_[(x-mean)/std,np.ones(len(x))]
    # Fixed regularization: the tiny validation split has no successful
    # episodes and cannot support success-based hyperparameter selection.
    penalty=1/(.1*len(y))
    def objective(weight):
        logits=design@weight;prob=expit(logits)
        loss=np.mean(np.logaddexp(0,logits)-y*logits)+.5*penalty*(weight[:-1]@weight[:-1])
        grad=design.T@(prob-y)/len(y);grad[:-1]+=penalty*weight[:-1]
        return loss,grad
    solved=minimize(objective,np.zeros(design.shape[1]),jac=True,method='L-BFGS-B',options=dict(maxiter=3000))
    if not solved.success:raise RuntimeError(solved.message)
    head=solved.x;prob=expit(np.c_[(vx-mean)/std,np.ones(len(vx))]@head)
    saved=dict(checkpoint_sha256=b.digest(checkpoint),mean=mean,std=std,coefficient=head[:-1],intercept=float(head[-1]),
        supervised_outcome_readout=True,not_a_safety_guarantee=True,strategies=['cross','bypass'],decision_clock_s=2.,
        training_groups=[r['group'] for r in train],validation_groups=[r['group'] for r in val],test_used_for_fitting=False)
    torch.save(saved,out/'typed_outcome.pt')
    b.save_json(out/'report.json',dict(checkpoint_sha256=b.digest(checkpoint),source_audit_sha256=b.digest(experiment/'data_audit.json'),
        training_samples=len(y),validation_samples=len(vy),training_positive_count=int(y.sum()),validation_positive_count=int(vy.sum()),
        validation_brier=float(np.mean((prob-vy)**2)),validation_scores=prob.tolist(),
        limitations=['Very small typed-strategy training set','Validation has no successful episodes; cannot establish calibration or choose thresholds',
            '0.24s dynamics prediction; complete-option outcome is separately supervised, not long-horizon physical imagination'],
        regularization_C_fixed=.1,train=train,val=val,test_used=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--experiment',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(2);fit(a.checkpoint,a.experiment,a.out)
